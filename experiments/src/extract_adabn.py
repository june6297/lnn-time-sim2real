"""X4(c) encoder AdaBN: re-estimate the BatchNorm statistics of the frozen MobileNetV2 on UNLABELLED real frames
of the three training flight blocks of each fold, then re-extract the features of all 128 real sequences.

Leave-one-flight-block-out: fold f (= flown seed 42..45) uses only frames of the other three blocks for the BN
statistics; its own (held-out) frames are only encoded. Writes artifacts/features/real_adabn_fold{f}.pt in the
same layout as real_resnet*.pt (features [N, 2560] fp16 in REAL_CACHE order, lengths).
A sanity check first re-encodes 256 frames with the original statistics and compares them with REAL_CACHE.

Usage: python extract_adabn.py cuda:3          (real side, as pre-registered)
       python extract_adabn.py cuda:3 sim      (post hoc, 2026-11-19: source side of the symmetric AdaBN)

Post hoc correction (after the first X4 results): AdaBN (Li et al.) normalises each domain with its own statistics.
The pre-registered implementation re-estimated the statistics on the real side only, while the classifier was
trained on sim features computed with the ImageNet statistics, so the two sides were normalised differently
(held-out accuracy fell below chance). 'sim' re-estimates the statistics on the unlabelled sim TRAINING frames and
re-encodes every sim frame -> artifacts/features/sim_adabn.pt (FeatureStore schema 1). adapt.py adabn_sym trains on
it and tests on real_adabn_fold{f}.pt. Both versions are reported.
"""
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import jcommon as jc
from feature_cache import FrozenMobileNetV2, image_transform


class Imgs(Dataset):
    def __init__(self, paths):
        self.paths, self.tf = paths, image_transform(224)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.tf(im.convert('RGB')), i


@torch.inference_mode()
def encode(enc, paths, dev):
    out = torch.zeros(len(paths), 2560)
    for x, idx in DataLoader(Imgs(paths), batch_size=128, num_workers=16):
        out[idx] = enc(x.to(dev)).float().cpu()
    return out


@torch.no_grad()
def adapt_bn(enc, paths, dev):
    for m in enc.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None  # cumulative average over all batches
    enc.train()
    for x, _ in DataLoader(Imgs(paths), batch_size=128, shuffle=True, num_workers=16,
                           generator=torch.Generator().manual_seed(0)):
        enc(x.to(dev))
    enc.eval()


def main_sim(dev):
    import csv
    from data import FeatureStore, load_episodes, load_manifest
    out = jc.XFEAT_DIR / 'sim_adabn.pt'
    if out.exists():
        print('exists', out)
        return
    rows = list(csv.DictReader(open(jc.LABELS_CSV)))
    names = [r['filename'] for r in rows]
    paths = [str(jc.IMAGE_DIR / n) for n in names]
    ref = FeatureStore(jc.CLEAN_CACHE, 2560)
    enc = FrozenMobileNetV2().to(dev).eval()
    chk = encode(enc, paths[:256], dev)
    r = ref.get_many(names[:256])
    rel = ((chk - r).norm() / r.norm()).item()
    cos = torch.nn.functional.cosine_similarity(chk, r, dim=1).min().item()
    # the clean cache was written in August in another environment: same pipeline, max |diff| 0.064 (identical on
    # CPU and GPU, i.e. image-library version), so the sim check uses relative error and cosine instead of max |diff|
    print('sanity (sim): relative L2 error %.2e, min cosine %.6f over 256 frames' % (rel, cos), flush=True)
    assert rel < 0.02 and cos > 0.999, 'sim feature pipeline mismatch'
    episodes = load_episodes(jc.LABELS_CSV, jc.TIMESTAMP_FORMAT)
    man = load_manifest(jc.SPLIT)
    train_names = [f.filename for e in man['splits']['train'] for f in episodes[int(e)].frames]
    adapt_bn(enc, [str(jc.IMAGE_DIR / n) for n in train_names], dev)
    f = encode(enc, paths, dev)
    torch.save(dict(schema_version=1, metadata=dict(encoder='mobilenetv2_pool1x2', bn='re-estimated on sim train frames'),
                    filenames=names, features=f.to(torch.float16)), out)
    print('sim adabn: frames', len(names), 'bn frames', len(train_names),
          'mean |Δfeature| vs clean cache %.4f' % (f - ref.get_many(names)).abs().mean().item(), flush=True)


def main():
    dev = torch.device(sys.argv[1])
    if len(sys.argv) > 2 and sys.argv[2] == 'sim':
        return main_sim(dev)
    payload = torch.load(jc.REAL_CACHE, weights_only=False)
    seqs = payload['sequences']
    paths = jc.real_frame_paths(seqs)
    block = np.concatenate([[s['flown_seed']] * len(s['opps']) for s in seqs])
    ref = torch.cat([s['features'].float() for s in seqs])
    enc = FrozenMobileNetV2().to(dev).eval()
    chk = encode(enc, paths[:256], dev)
    err = (chk - ref[:256]).abs().max().item()
    print('sanity: max |re-encoded - cache| over 256 frames = %.4g (fp16 cache)' % err, flush=True)
    assert err < 0.05, 'feature pipeline mismatch'
    for fold in jc.ORIG_SEEDS:
        out = jc.XFEAT_DIR / f'real_adabn_fold{fold}.pt'
        if out.exists():
            continue
        enc = FrozenMobileNetV2().to(dev).eval()
        pool = [p for p, b in zip(paths, block) if b != fold]
        adapt_bn(enc, pool, dev)
        f = encode(enc, paths, dev)
        torch.save(dict(features=f.to(torch.float16), lengths=[len(s['opps']) for s in seqs], fold=fold,
                        n_pool_frames=len(pool)), out)
        print('fold', fold, 'pool frames', len(pool), 'mean |Δfeature| vs original %.4f' % (f - ref).abs().mean().item(),
              flush=True)


if __name__ == '__main__':
    main()
