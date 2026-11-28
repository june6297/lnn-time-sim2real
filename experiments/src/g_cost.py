"""G round encoder cost (docs/07_보완진단설계_사전고정.md §10). CPU only.

Encoders exactly as used for feature extraction (feature_cache.FrozenMobileNetV2, extract_encoders.Frozen,
extract_fm.LeftRightTokens): batch 1, 3 x 224 x 224, eval + inference_mode, fp32.
  parameters  all parameters of the extraction module, and the subset that receives a gradient from the output
              (= parameters actually used); both are reported
  FLOPs       torch.utils.flop_counter.FlopCounterMode total (multiply and add counted separately: 1 MAC = 2 FLOPs)
  ViT         counted with timm fused attention switched off (explicit q@k^T and attn@v matmuls). Checks: features
              of the unfused path equal the fused path (max relative difference <= 1e-4), and the counted bmm FLOPs
              equal the analytic 4 N^2 d per block within 1 % (N tokens incl. prefix, d embedding width).
Policy heads: per decision with a full 10-frame window; for nn.LSTM / nn.LSTMCell modules that the counter does
not count, an analytic 4 H (I + H) MACs per step is added and flagged.
Not counted (table note): element-wise operations, pooling, image resizing and normalisation.

Output: results/g_cost.csv and results/g_cost_check.json (or $G_RES).
Usage: python g_cost.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

import jcommon as jc

RES = Path(os.environ['G_RES']) if os.environ.get('G_RES') else jc.J / 'results'
torch.set_num_threads(8)
torch.manual_seed(0)


def count_flops(fn):
    fc = FlopCounterMode(display=False)
    with fc:
        out = fn()
    by_op = {str(k): int(v) for k, v in fc.get_flop_counts().get('Global', {}).items()}
    return int(fc.get_total_flops()), by_op, fc.get_flop_counts(), out


def used_params(module, fn):
    ps = [p for p in module.parameters()]
    old = [p.requires_grad for p in ps]
    for p in ps:
        p.grad = None
        p.requires_grad_(True)
    with torch.enable_grad():
        fn().float().sum().backward()
    used = sum(p.numel() for p in ps if p.grad is not None)
    for p, r in zip(ps, old):
        p.grad = None
        p.requires_grad_(r)
    return used, sum(p.numel() for p in ps)


def encoders():
    from extract_encoders import Frozen
    from extract_fm import MODELS, LeftRightTokens
    from feature_cache import FrozenMobileNetV2
    yield 'MobileNetV2', FrozenMobileNetV2(pool_width=2, pretrained=True), 'cnn'
    yield 'ResNet-18', Frozen('resnet18'), 'cnn'
    yield 'ResNet-50', Frozen('resnet50'), 'cnn'
    names = {'dinov2_s14': 'DINOv2-S/14', 'dinov2_b14': 'DINOv2-B/14', 'clip_b16': 'CLIP ViT-B/16'}
    for k, label in names.items():
        yield label, LeftRightTokens(MODELS[k]), 'vit'


def encoder_rows():
    rows, checks = [], {}
    x = torch.randn(1, 3, 224, 224)
    for name, m, kind in encoders():
        m = m.eval()
        with torch.inference_mode():
            f_ref = m(x)
        chk = {}
        if kind == 'vit':
            attn = [mod for mod in m.modules() if hasattr(mod, 'fused_attn')]
            fused_total, fused_ops, _, _ = count_flops(lambda: m(x))
            for mod in attn:
                mod.fused_attn = False
            with torch.inference_mode():
                f_unf = m(x)
            rel = float(((f_unf - f_ref).abs().max() / f_ref.abs().max()).item())
            net = m.net
            n_tok = net.patch_embed.num_patches + net.num_prefix_tokens
            d = net.embed_dim
            chk.update(fused_path_total_flops=fused_total, fused_path_ops=fused_ops, unfused_vs_fused_max_rel=rel,
                       tokens=int(n_tok), width=int(d), blocks=len(net.blocks), attention_modules=len(attn))
        with torch.inference_mode():
            total, ops, _, out = count_flops(lambda: m(x))
        used, allp = used_params(m, lambda: m(x))
        if kind == 'vit':
            bmm = sum(v for k, v in ops.items() if 'bmm' in k)
            analytic = chk['blocks'] * 4 * chk['tokens'] ** 2 * chk['width']
            chk.update(counted_attention_bmm_flops=bmm, analytic_attention_flops=analytic,
                       attention_rel_diff=abs(bmm - analytic) / analytic,
                       pass_features=chk['unfused_vs_fused_max_rel'] <= 1e-4,
                       pass_attention=abs(bmm - analytic) / analytic <= 0.01)
        chk['counted_ops'] = ops
        checks[name] = chk
        rows.append(dict(part='encoder', model=name, feature_dim=int(out.shape[1]), params_M=allp / 1e6,
                         params_used_M=used / 1e6, GFLOPs=total / 1e9, GMACs=total / 2e9, analytic_added_GMACs=0.0))
        print(name, rows[-1], file=sys.stderr, flush=True)
    return rows, checks


def head_rows():
    from models_j import build_model_j
    rows, checks = [], {}
    names = {'sf': 'Single-frame', 'lstm': 'LSTM', 'lstm_dt': 'LSTM+Δt', 'cfc': 'CfC', 'cfc_pure': 'CfC-pure',
             'ltc': 'LTC', 'lstm_decay': 'Decay LSTM'}
    for v, label in names.items():
        ck = torch.load(jc.ART / 'checkpoints' / jc.variant_dirname(v, 100) / 'best.pt', map_location='cpu',
                        weights_only=False)
        st = ck['delta_t_stats']
        net = build_model_j(ck['model_name'], input_size=int(ck['input_size']), model_config=ck['model_config'],
                            delta_t_mean=float(st['mean']), delta_t_std=float(st['std']))
        net.load_state_dict(ck['model_state'])
        net.eval()
        for p in net.parameters():   # FlopCounterMode's module tracker fails on modules called with a Parameter
            p.requires_grad_(False)   # (ncps LTC softplus) under inference_mode; counts are unaffected
        T = 10
        feats = torch.randn(1, T, int(ck['input_size']))
        dt = torch.full((1, T), float(st['mean']))
        dt[:, 0] = 0.0
        lengths = torch.tensor([T])
        calls = []
        hooks = []
        for name, mod in net.named_modules():
            if isinstance(mod, (nn.LSTM, nn.LSTMCell)):
                def hook(mod, inp, out, name=name):
                    steps = T if isinstance(mod, nn.LSTM) else 1
                    calls.append((name, 4 * mod.hidden_size * (mod.input_size + mod.hidden_size) * steps))
                hooks.append(mod.register_forward_hook(hook))
        with torch.inference_mode():
            total, ops, per_mod, _ = count_flops(lambda: net(feats, dt, lengths))
        for h in hooks:
            h.remove()
        added = 0
        flagged = []
        for name, macs in calls:
            counted = sum(sum(c.values()) for k, c in per_mod.items() if k.endswith('.' + name))
            if counted == 0:
                added += macs
                flagged.append(name)
        n_params = sum(p.numel() for p in net.parameters())
        rows.append(dict(part='head', model=label, feature_dim=int(ck['input_size']), params_M=n_params / 1e6,
                         params_used_M=float('nan'), GFLOPs=(total + 2 * added) / 1e9,
                         GMACs=(total / 2 + added) / 1e9, analytic_added_GMACs=added / 1e9))
        checks[label] = dict(counted_flops=total, counted_ops=ops, analytic_modules=sorted(set(flagged)),
                             analytic_macs=added)
        print(label, rows[-1], file=sys.stderr, flush=True)
    return rows, checks


def main():
    RES.mkdir(parents=True, exist_ok=True)
    er, ec = encoder_rows()
    hr, hc = head_rows()
    pd.DataFrame(er + hr).to_csv(RES / 'g_cost.csv', index=False)
    (RES / 'g_cost_check.json').write_text(json.dumps(dict(torch=torch.__version__, encoders=ec, heads=hc), indent=1,
                                                      default=str))


if __name__ == '__main__':
    main()
