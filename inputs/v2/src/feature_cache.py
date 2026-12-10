from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
from common import sha256_file


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FrozenMobileNetV2(nn.Module):
    """Frozen MobileNetV2 with 1x2 pooling, yielding 2560-d features."""

    def __init__(self, pool_width: int = 2, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v2(weights=weights)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, pool_width))
        self.output_dim = 1280 * pool_width
        for parameter in self.parameters():
            parameter.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(images)).flatten(1)


def image_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class UniqueImageDataset(Dataset):
    def __init__(self, image_dir: Path, filenames: Sequence[str], image_size: int):
        self.image_dir = image_dir
        self.filenames = list(filenames)
        self.transform = image_transform(image_size)

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        filename = self.filenames[index]
        with Image.open(self.image_dir / filename) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, filename


@torch.inference_mode()
def extract_feature_cache(
    *,
    csv_path: Path,
    image_dir: Path,
    filenames: Sequence[str],
    output_path: Path,
    device: torch.device,
    image_size: int,
    pool_width: int,
    batch_size: int,
    num_workers: int,
    cache_dtype: str,
) -> dict:
    # 온라인 추론은 FrozenMobileNetV2와 image_transform만 사용한다. tqdm을
    # 여기서 불러와 비행용 최소 환경이 학습 전용 패키지에 의존하지 않게 한다.
    from tqdm import tqdm

    unique_filenames = list(dict.fromkeys(filenames))
    if len(unique_filenames) != len(filenames):
        raise ValueError("Feature extraction received duplicate filenames")

    dataset = UniqueImageDataset(image_dir, unique_filenames, image_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    encoder = FrozenMobileNetV2(pool_width=pool_width, pretrained=True).to(device).eval()
    feature_chunks: list[torch.Tensor] = []
    observed_names: list[str] = []

    for images, names in tqdm(loader, desc="extract MobileNetV2 features"):
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            batch_features = encoder(images)
        feature_chunks.append(batch_features.detach().cpu())
        observed_names.extend(names)

    features = torch.cat(feature_chunks, dim=0)
    if cache_dtype == "float16":
        features = features.to(torch.float16)
    elif cache_dtype == "float32":
        features = features.to(torch.float32)
    else:
        raise ValueError(f"Unsupported cache dtype {cache_dtype!r}")

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "encoder": "mobilenet_v2_imagenet1k_v1",
        "pool": [1, pool_width],
        "image_size": image_size,
        "feature_dim": int(features.shape[1]),
        "dtype": str(features.dtype),
        "image_count": int(features.shape[0]),
        "labels_csv_sha256": sha256_file(csv_path),
        "normalization_mean": list(IMAGENET_MEAN),
        "normalization_std": list(IMAGENET_STD),
    }
    payload = {
        "schema_version": 1,
        "metadata": metadata,
        "filenames": observed_names,
        "features": features,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output_path)
    return metadata
