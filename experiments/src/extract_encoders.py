"""EXPLORATORY: frozen ImageNet ResNet-18 / ResNet-50 features (1x2 pooling, as for MobileNetV2) for all sim
images and all real decision frames, to check whether the sim-to-real gap is specific to the encoder."""
import csv
import sys

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50

import jcommon as jc
from feature_cache import image_transform


class Frozen(nn.Module):
    def __init__(self, name):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1) if name == 'resnet18' else \
            resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.body = nn.Sequential(*list(net.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d((1, 2))

    def forward(self, x):
        return self.pool(self.body(x)).flatten(1)


class Imgs(Dataset):
    def __init__(self, paths):
        self.paths, self.tf = paths, image_transform(224)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.tf(im.convert('RGB')), i


@torch.inference_mode()
def extract(enc, paths, dev):
    out = None
    for x, idx in DataLoader(Imgs(paths), batch_size=128, num_workers=24):
        with torch.autocast('cuda'):
            f = enc(x.to(dev)).float().cpu()
        if out is None:
            out = torch.zeros(len(paths), f.shape[1])
        out[idx] = f
    return out.to(torch.float16)


if __name__ == '__main__':
    import glob
    import json
    import os
    dev = torch.device(sys.argv[1])
    rows = list(csv.DictReader(open(jc.LABELS_CSV)))
    real = torch.load(jc.REAL_CACHE, weights_only=False)['sequences']
    real_paths = []
    for s in real:
        att = jc.REAL_ROOT / s['trial'] / s['attempt']
        tr = [json.loads(line) for line in open(att / 'trace.jsonl') if line.strip()]
        tr = [r for r in tr if r.get('encounter_index', 1) == 1 and r.get('frame_file') and r.get('raw_capture_stamp_sec')]
        assert len(tr) == len(s['opps'])
        real_paths += [str(att / 'frames' / r['frame_file']) for r in tr]
    for name in ('resnet18', 'resnet50'):
        enc = Frozen(name).to(dev).eval()
        sim = extract(enc, [str(jc.IMAGE_DIR / r['filename']) for r in rows], dev)
        rf = extract(enc, real_paths, dev)
        torch.save(dict(schema_version=1, metadata=dict(encoder=name, labels_csv_sha256=None),
                        filenames=[r['filename'] for r in rows], features=sim), jc.FEAT_DIR / f'sim_{name}.pt')
        torch.save(dict(features=rf, lengths=[len(s['opps']) for s in real]), jc.FEAT_DIR / f'real_{name}.pt')
        print(name, sim.shape, rf.shape)
