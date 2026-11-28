"""X5: frozen foundation-model features (public timm weights) for all sim images and all real decision frames.

  dinov2_s14  vit_small_patch14_dinov2.lvd142m   (384-d tokens)
  dinov2_b14  vit_base_patch14_dinov2.lvd142m    (768-d tokens)
  clip_b16    vit_base_patch16_clip_224.openai   (768-d tokens)

Input 224 x 224 (same resize as the MobileNetV2 pipeline, no crop), each model's own normalisation. The left/right
decision needs spatial information, so instead of the CLS token the final patch tokens are averaged over the left
and right halves of the grid (the 1x2 pooling used for the CNNs) -> 2 x D features. Writes features/sim_<name>.pt
(FeatureStore layout) and features/real_<name>.pt (REAL_CACHE order), as extract_encoders.py does for ResNets.

Usage: python extract_fm.py cuda:3 [name ...]        (python extract_fm.py cuda:3 --check  : 8 images per model)
"""
import csv
import sys

import timm
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import jcommon as jc

MODELS = {'dinov2_s14': 'vit_small_patch14_dinov2.lvd142m', 'dinov2_b14': 'vit_base_patch14_dinov2.lvd142m',
          'clip_b16': 'vit_base_patch16_clip_224.openai'}


class Imgs(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.tf(im.convert('RGB')), i


class LeftRightTokens(torch.nn.Module):
    def __init__(self, timm_name):
        super().__init__()
        kw = dict(img_size=224) if 'dinov2' in timm_name else {}
        self.net = timm.create_model(timm_name, pretrained=True, num_classes=0, **kw).eval()
        self.grid = self.net.patch_embed.grid_size
        self.prefix = self.net.num_prefix_tokens
        cfg = self.net.pretrained_cfg
        self.tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(cfg['mean'], cfg['std'])])

    def forward(self, x):
        tok = self.net.forward_features(x)[:, self.prefix:]
        gh, gw = self.grid
        tok = tok.reshape(x.shape[0], gh, gw, -1)
        half = gw // 2
        return torch.cat([tok[:, :, :half].mean((1, 2)), tok[:, :, gw - half:].mean((1, 2))], 1)


@torch.inference_mode()
def extract(enc, paths, dev):
    out = None
    for x, idx in DataLoader(Imgs(paths, enc.tf), batch_size=128, num_workers=16):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            f = enc(x.to(dev)).float().cpu()
        if out is None:
            out = torch.zeros(len(paths), f.shape[1])
        out[idx] = f
    return out.to(torch.float16)


if __name__ == '__main__':
    dev = torch.device(sys.argv[1])
    check = '--check' in sys.argv
    names = [a for a in sys.argv[2:] if a != '--check'] or list(MODELS)
    rows = list(csv.DictReader(open(jc.LABELS_CSV)))
    real = torch.load(jc.REAL_CACHE, weights_only=False)['sequences']
    real_paths = jc.real_frame_paths(real)
    if check:
        for name in names:
            enc = LeftRightTokens(MODELS[name]).to(dev).eval()
            f = extract(enc, real_paths[:8], dev)
            print(name, 'grid', enc.grid, 'prefix', enc.prefix, 'features', tuple(f.shape),
                  'finite', bool(torch.isfinite(f.float()).all()), 'mean %.3f' % f.float().mean())
        sys.exit(0)
    for name in names:
        if (jc.XFEAT_DIR / f'real_{name}.pt').exists():
            print('exists', name)
            continue
        enc = LeftRightTokens(MODELS[name]).to(dev).eval()
        print(name, 'grid', enc.grid, 'prefix tokens', enc.prefix, flush=True)
        sim = extract(enc, [str(jc.IMAGE_DIR / r['filename']) for r in rows], dev)
        rf = extract(enc, real_paths, dev)
        torch.save(dict(schema_version=1, metadata=dict(encoder=name, timm=MODELS[name], pooling='left/right patch mean'),
                        filenames=[r['filename'] for r in rows], features=sim), jc.XFEAT_DIR / f'sim_{name}.pt')
        torch.save(dict(features=rf, lengths=[len(s['opps']) for s in real]), jc.XFEAT_DIR / f'real_{name}.pt')
        print(name, tuple(sim.shape), tuple(rf.shape), 'finite', bool(torch.isfinite(sim.float()).all()), flush=True)
