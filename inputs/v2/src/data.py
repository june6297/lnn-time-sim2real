from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from torch.utils.data import Dataset

from common import sha256_file, stable_seed


LABEL_MAP = {"left": 0, "right": 1}
LABEL_NAMES = ("left", "right")


@dataclass(frozen=True)
class FrameRecord:
    episode_id: int
    frame_idx: int
    timestamp_text: str
    timestamp: datetime
    filename: str
    label: str


@dataclass(frozen=True)
class Episode:
    episode_id: int
    frames: tuple[FrameRecord, ...]
    label: str


def load_episodes(csv_path: Path, timestamp_format: str) -> dict[int, Episode]:
    grouped: dict[int, list[FrameRecord]] = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"episode_id", "frame_idx", "timestamp", "filename", "label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV columns must contain {sorted(required)}")
        for row in reader:
            label = row["label"].strip().lower()
            if label not in LABEL_MAP:
                raise ValueError(f"Unknown label {label!r}")
            timestamp_text = row["timestamp"].strip()
            record = FrameRecord(
                episode_id=int(row["episode_id"]),
                frame_idx=int(row["frame_idx"]),
                timestamp_text=timestamp_text,
                timestamp=datetime.strptime(timestamp_text, timestamp_format),
                filename=row["filename"].strip(),
                label=label,
            )
            grouped[record.episode_id].append(record)

    episodes: dict[int, Episode] = {}
    for episode_id, frames in grouped.items():
        ordered = tuple(sorted(frames, key=lambda item: item.frame_idx))
        labels = {frame.label for frame in ordered}
        if len(labels) != 1:
            raise ValueError(f"Episode {episode_id} contains mixed labels: {sorted(labels)}")
        episodes[episode_id] = Episode(episode_id, ordered, ordered[-1].label)
    if not episodes:
        raise ValueError(f"No episodes found in {csv_path}")
    return episodes


def validate_images(episodes: dict[int, Episode], image_dir: Path) -> list[str]:
    missing = []
    for episode in episodes.values():
        for frame in episode.frames:
            if not (image_dir / frame.filename).is_file():
                missing.append(frame.filename)
    return missing


def split_episode_ids(
    episode_ids: Sequence[int], train_ratio: float, val_ratio: float, seed: int
) -> dict[str, list[int]]:
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1:
        raise ValueError("Ratios must satisfy train>0, val>=0 and train+val<1")
    shuffled = sorted(episode_ids)
    random.Random(seed).shuffle(shuffled)
    n_train = int(len(shuffled) * train_ratio)
    n_val = int(len(shuffled) * val_ratio)
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


def delta_t_values(episodes: dict[int, Episode], episode_ids: Iterable[int]) -> list[float]:
    values: list[float] = []
    for episode_id in episode_ids:
        frames = episodes[episode_id].frames
        values.extend(
            (frames[index].timestamp - frames[index - 1].timestamp).total_seconds()
            for index in range(1, len(frames))
        )
    return values


def delta_t_stats(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0, "mean": 0.1, "std": 1.0, "min": 0.0, "max": 0.0}
    tensor = torch.tensor(values, dtype=torch.float64)
    std = float(tensor.std(unbiased=False).item())
    return {
        "count": len(values),
        "mean": float(tensor.mean().item()),
        "std": max(std, 1e-6),
        "min": float(tensor.min().item()),
        "max": float(tensor.max().item()),
    }


def build_split_manifest(
    csv_path: Path,
    episodes: dict[int, Episode],
    train_ratio: float,
    val_ratio: float,
    seed: int,
    window_size: int,
) -> dict[str, Any]:
    splits = split_episode_ids(list(episodes), train_ratio, val_ratio, seed)
    all_split_ids = [episode_id for values in splits.values() for episode_id in values]
    if len(all_split_ids) != len(set(all_split_ids)) or set(all_split_ids) != set(episodes):
        raise RuntimeError("Split construction produced overlap or omitted episodes")

    stats: dict[str, Any] = {}
    for split, episode_ids in splits.items():
        labels = Counter(episodes[item].label for item in episode_ids)
        frames = sum(len(episodes[item].frames) for item in episode_ids)
        stats[split] = {
            "episodes": len(episode_ids),
            "frames_and_causal_windows": frames,
            "left_episodes": labels.get("left", 0),
            "right_episodes": labels.get("right", 0),
        }

    train_dt = delta_t_stats(delta_t_values(episodes, splits["train"]))
    return {
        "schema_version": 1,
        "csv_path": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "seed": seed,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "window_size": window_size,
        "splits": splits,
        "statistics": stats,
        "train_delta_t_seconds": train_dt,
    }


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def validate_manifest(manifest: dict[str, Any], csv_path: Path, episodes: dict[int, Episode]) -> None:
    if manifest.get("csv_sha256") != sha256_file(csv_path):
        raise RuntimeError(
            "The labels CSV changed after the split manifest was created. "
            "Create a new manifest deliberately before training."
        )
    split_ids = {
        split: {int(item) for item in manifest["splits"][split]}
        for split in ("train", "val", "test")
    }
    if split_ids["train"] & split_ids["val"] or split_ids["train"] & split_ids["test"] \
            or split_ids["val"] & split_ids["test"]:
        raise RuntimeError("Episode overlap detected in split manifest")
    if set().union(*split_ids.values()) != set(episodes):
        raise RuntimeError("Split manifest does not cover the current episode set")


class FeatureStore:
    def __init__(self, cache_path: Path, expected_dim: int | None = None):
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if payload.get("schema_version") != 1:
            raise ValueError(f"Unsupported feature cache schema in {cache_path}")
        self.metadata = payload["metadata"]
        self.filenames: list[str] = payload["filenames"]
        self.features: torch.Tensor = payload["features"].contiguous()
        if self.features.ndim != 2 or len(self.filenames) != self.features.shape[0]:
            raise ValueError("Feature cache filenames/features shape mismatch")
        if expected_dim is not None and self.features.shape[1] != expected_dim:
            raise ValueError(
                f"Expected feature dim {expected_dim}, got {self.features.shape[1]}"
            )
        self.index = {name: index for index, name in enumerate(self.filenames)}
        if len(self.index) != len(self.filenames):
            raise ValueError("Feature cache contains duplicate filenames")

    def get_many(self, filenames: Sequence[str]) -> torch.Tensor:
        try:
            indices = [self.index[name] for name in filenames]
        except KeyError as error:
            raise KeyError(f"Missing feature for {error.args[0]}") from error
        return self.features[indices].to(dtype=torch.float32)


class CausalWindowDataset(Dataset):
    def __init__(
        self,
        episodes: dict[int, Episode],
        episode_ids: Sequence[int],
        feature_store: FeatureStore,
        window_size: int = 10,
        min_prefix_length: int = 1,
        max_delta_t_seconds: float = 1.0,
    ):
        if window_size < 1 or min_prefix_length < 1 or min_prefix_length > window_size:
            raise ValueError("Require 1 <= min_prefix_length <= window_size")
        self.episodes = episodes
        self.episode_ids = [int(item) for item in episode_ids]
        self.feature_store = feature_store
        self.window_size = window_size
        self.max_delta_t_seconds = max_delta_t_seconds
        self.windows: list[tuple[int, int]] = []
        for episode_id in self.episode_ids:
            frame_count = len(episodes[episode_id].frames)
            self.windows.extend(
                (episode_id, end_index)
                for end_index in range(min_prefix_length - 1, frame_count)
            )

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_id, end_index = self.windows[index]
        episode = self.episodes[episode_id]
        start_index = max(0, end_index - self.window_size + 1)
        frames = episode.frames[start_index:end_index + 1]
        features = self.feature_store.get_many([frame.filename for frame in frames])

        deltas = [0.0]
        for frame_index in range(1, len(frames)):
            value = (frames[frame_index].timestamp - frames[frame_index - 1].timestamp).total_seconds()
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    f"Non-positive delta_t in episode {episode_id}: {value}"
                )
            deltas.append(min(value, self.max_delta_t_seconds))

        return {
            "features": features,
            "delta_t": torch.tensor(deltas, dtype=torch.float32),
            "label": LABEL_MAP[episode.label],
            "episode_id": episode_id,
            "end_frame_idx": frames[-1].frame_idx,
            "filenames": tuple(frame.filename for frame in frames),
            "original_length": len(frames),
            "dropped_count": 0,
        }


def _accumulated_deltas(delta_t: torch.Tensor, kept_indices: list[int]) -> torch.Tensor:
    result: list[float] = []
    previous = -1
    for kept in kept_indices:
        start = 0 if previous < 0 else previous + 1
        result.append(float(delta_t[start:kept + 1].sum().item()))
        previous = kept
    return torch.tensor(result, dtype=torch.float32)


def corrupt_window(sample: dict[str, Any], condition: dict[str, Any], seed: int) -> dict[str, Any]:
    kind = condition["kind"]
    if kind == "none" or sample["features"].shape[0] <= 1:
        return sample

    length = int(sample["features"].shape[0])
    rng = random.Random(stable_seed(seed, condition["name"], sample["episode_id"], sample["end_frame_idx"]))
    candidates = list(range(length - 1))  # 마지막 관측은 동일 평가 시점을 위해 항상 보존

    if kind == "independent":
        rate = float(condition["drop_rate"])
        if not 0.0 <= rate < 1.0:
            raise ValueError(f"Invalid drop rate {rate}")
        dropped = {index for index in candidates if rng.random() < rate}
    elif kind == "burst":
        burst_length = min(int(condition["burst_length"]), len(candidates))
        if burst_length <= 0:
            dropped = set()
        else:
            start = rng.randint(0, len(candidates) - burst_length)
            dropped = set(range(start, start + burst_length))
    else:
        raise ValueError(f"Unknown corruption kind {kind!r}")

    kept = [index for index in range(length) if index not in dropped]
    result = dict(sample)
    result["features"] = sample["features"][kept]
    result["delta_t"] = _accumulated_deltas(sample["delta_t"], kept)
    result["filenames"] = tuple(sample["filenames"][index] for index in kept)
    result["original_length"] = length
    result["dropped_count"] = len(dropped)
    return result


class CorruptedWindowDataset(Dataset):
    def __init__(self, base: Dataset, condition: dict[str, Any], seed: int):
        self.base = base
        self.condition = condition
        self.seed = seed

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return corrupt_window(self.base[index], self.condition, self.seed)


def collate_windows(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    lengths = torch.tensor([sample["features"].shape[0] for sample in samples], dtype=torch.long)
    batch_size = len(samples)
    max_length = int(lengths.max().item())
    feature_dim = samples[0]["features"].shape[1]
    features = torch.zeros(batch_size, max_length, feature_dim, dtype=torch.float32)
    delta_t = torch.zeros(batch_size, max_length, dtype=torch.float32)
    labels = torch.tensor([sample["label"] for sample in samples], dtype=torch.long)

    for row, sample in enumerate(samples):
        length = int(lengths[row].item())
        features[row, :length] = sample["features"]
        delta_t[row, :length] = sample["delta_t"]

    return {
        "features": features,
        "delta_t": delta_t,
        "lengths": lengths,
        "labels": labels,
        "episode_ids": [sample["episode_id"] for sample in samples],
        "end_frame_indices": [sample["end_frame_idx"] for sample in samples],
        "original_lengths": [
            int(sample.get("original_length", sample["features"].shape[0]))
            for sample in samples
        ],
        "dropped_counts": [int(sample.get("dropped_count", 0)) for sample in samples],
    }
