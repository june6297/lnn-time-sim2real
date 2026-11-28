"""Episode-consistent appearance augmentation: K augmented copies of every sim image, frozen MobileNetV2 features.

Copy k of episode e uses one parameter set drawn from stable_seed('aa', e, k) for all frames of e
(crop box, colour, gamma, grayscale, blur); pixel noise is redrawn per frame with the episode sigma.
No horizontal flip (label geometry would change).
"""
import csv
import random
import sys

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import jcommon as jc
from feature_cache import IMAGENET_MEAN, IMAGENET_STD, FrozenMobileNetV2

K = 8


def episode_params(ep: int, k: int) -> dict:
    r = random.Random(jc.stable_seed('aa', ep, k))
    area = r.uniform(0.8, 1.0)
    aspect = r.uniform(0.9, 1.1)
    w = min(1.0, (area * aspect) ** 0.5)
    h = min(1.0, (area / aspect) ** 0.5)
    return dict(w=w, h=h, x=r.uniform(0, 1 - w), y=r.uniform(0, 1 - h),
                bright=r.uniform(0.6, 1.4), contrast=r.uniform(0.6, 1.4), sat=r.uniform(0.5, 1.5),
                hue=r.uniform(-0.05, 0.05), gamma=r.uniform(0.7, 1.5), gray=r.random() < 0.1,
                blur=r.uniform(0.1, 1.5) if r.random() < 0.5 else 0.0,
                noise=r.uniform(0.0, 0.03) if r.random() < 0.5 else 0.0)


def augment(img: Image.Image, p: dict, frame_seed: int) -> torch.Tensor:
    W, H = img.size
    img = img.crop((int(p['x'] * W), int(p['y'] * H), int((p['x'] + p['w']) * W), int((p['y'] + p['h']) * H)))
    x = TF.to_tensor(TF.resize(img, [224, 224]))
    x = TF.adjust_brightness(x, p['bright'])
    x = TF.adjust_contrast(x, p['contrast'])
    x = TF.adjust_saturation(x, p['sat'])
    x = TF.adjust_hue(x, p['hue'])
    x = TF.adjust_gamma(x, p['gamma'])
    if p['gray']:
        x = TF.rgb_to_grayscale(x, num_output_channels=3)
    if p['blur'] > 0:
        x = TF.gaussian_blur(x, kernel_size=7, sigma=p['blur'])
    if p['noise'] > 0:
        g = torch.Generator().manual_seed(frame_seed % (2 ** 63))
        x = x + torch.randn(x.shape, generator=g) * p['noise']
    x = x.clamp(0, 1)
    return TF.normalize(x, IMAGENET_MEAN, IMAGENET_STD)


class AugSet(Dataset):
    def __init__(self, rows):
        self.items = [(r['filename'], int(r['episode_id']), k) for k in range(1, K + 1) for r in rows]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        fn, ep, k = self.items[i]
        with Image.open(jc.IMAGE_DIR / fn) as im:
            x = augment(im.convert('RGB'), episode_params(ep, k), jc.stable_seed('aa-noise', fn, k))
        return x, i


if __name__ == '__main__':
    dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
    rows = list(csv.DictReader(open(jc.LABELS_CSV)))
    ds = AugSet(rows)
    enc = FrozenMobileNetV2(pool_width=2, pretrained=True).to(dev).eval()
    out = torch.zeros(len(ds), 2560, dtype=torch.float16)
    loader = DataLoader(ds, batch_size=256, num_workers=32, shuffle=False)
    with torch.inference_mode():
        for n, (x, idx) in enumerate(loader):
            with torch.autocast('cuda'):
                f = enc(x.to(dev, non_blocking=True))
            out[idx] = f.float().cpu().to(torch.float16)
            if n % 20 == 0:
                print(n, len(loader), file=sys.stderr)
    filenames = [r['filename'] for r in rows]
    feats = out.view(K, len(rows), 2560)  # copy-major
    torch.save(dict(schema=1, K=K, filenames=filenames, features=feats,
                    params={f'{ep}_{k}': episode_params(ep, k) for ep in {int(r['episode_id']) for r in rows}
                            for k in range(1, K + 1)}), jc.AUG_CACHE)
    print('saved', feats.shape)
