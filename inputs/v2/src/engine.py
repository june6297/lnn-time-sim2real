from __future__ import annotations

from collections import Counter
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def classification_metrics(labels: list[int], predictions: list[int]) -> dict[str, Any]:
    if len(labels) != len(predictions) or not labels:
        raise ValueError("Metrics require equal non-empty labels and predictions")
    confusion = [[0, 0], [0, 0]]
    for truth, prediction in zip(labels, predictions):
        confusion[truth][prediction] += 1
    accuracy = sum(int(a == b) for a, b in zip(labels, predictions)) / len(labels)
    recalls = []
    f1_values = []
    for klass in (0, 1):
        true_positive = confusion[klass][klass]
        false_negative = sum(confusion[klass]) - true_positive
        false_positive = sum(confusion[row][klass] for row in (0, 1)) - true_positive
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        f1_values.append(f1)
    return {
        "samples": len(labels),
        "accuracy": accuracy,
        "balanced_accuracy": sum(recalls) / 2,
        "macro_f1": sum(f1_values) / 2,
        "confusion_matrix": confusion,
        "label_counts": dict(Counter(labels)),
    }


def grouped_metrics(
    labels: list[int], predictions: list[int], identities: list[dict[str, int]]
) -> dict[str, Any]:
    if not (len(labels) == len(predictions) == len(identities)):
        raise ValueError("Grouped metrics inputs must have equal lengths")
    episode_correct: dict[int, list[int]] = {}
    final_by_episode: dict[int, tuple[int, int, int]] = {}
    for truth, prediction, identity in zip(labels, predictions, identities):
        episode_id = identity["episode_id"]
        end_frame_idx = identity["end_frame_idx"]
        episode_correct.setdefault(episode_id, []).append(int(truth == prediction))
        previous = final_by_episode.get(episode_id)
        if previous is None or end_frame_idx > previous[0]:
            final_by_episode[episode_id] = (end_frame_idx, truth, prediction)
    episode_macro_accuracy = sum(
        sum(values) / len(values) for values in episode_correct.values()
    ) / len(episode_correct)
    final_labels = [item[1] for item in final_by_episode.values()]
    final_predictions = [item[2] for item in final_by_episode.values()]
    return {
        "episode_count": len(episode_correct),
        "episode_macro_accuracy": episode_macro_accuracy,
        "final_endpoint": classification_metrics(final_labels, final_predictions),
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    gradient_clip: float = 1.0,
    description: str = "eval",
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total = 0
    correct = 0
    correct_by_episode: dict[int, list[int]] = {}

    context = torch.enable_grad if training else torch.no_grad
    with context():
        for batch in tqdm(loader, desc=description, leave=False):
            features = batch["features"].to(device, non_blocking=True)
            delta_t = batch["delta_t"].to(device, non_blocking=True)
            lengths = batch["lengths"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(features, delta_t, lengths)
                loss = criterion(logits, labels)
            if training:
                if scaler is None:
                    raise ValueError("Training requires a GradScaler")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                scaler.step(optimizer)
                scaler.update()
            batch_size = labels.shape[0]
            total += batch_size
            total_loss += float(loss.item()) * batch_size
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            predictions = logits.argmax(dim=1).detach().cpu().tolist()
            truths = labels.detach().cpu().tolist()
            for episode_id, truth, prediction in zip(
                batch["episode_ids"], truths, predictions
            ):
                correct_by_episode.setdefault(int(episode_id), []).append(
                    int(truth == prediction)
                )
    episode_macro_accuracy = sum(
        sum(values) / len(values) for values in correct_by_episode.values()
    ) / len(correct_by_episode)
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "episode_macro_accuracy": episode_macro_accuracy,
    }


@torch.inference_mode()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[list[int], list[int], list[dict[str, int]]]:
    model.eval()
    labels_all: list[int] = []
    predictions_all: list[int] = []
    identities: list[dict[str, int]] = []
    for batch in tqdm(loader, desc="predict", leave=False):
        features = batch["features"].to(device, non_blocking=True)
        delta_t = batch["delta_t"].to(device, non_blocking=True)
        lengths = batch["lengths"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(features, delta_t, lengths)
        predictions = logits.argmax(dim=1).cpu().tolist()
        labels = batch["labels"].tolist()
        predictions_all.extend(predictions)
        labels_all.extend(labels)
        identities.extend(
            {
                "episode_id": int(episode_id),
                "end_frame_idx": int(frame_idx),
                "original_length": int(original_length),
                "observed_length": int(observed_length),
                "dropped_count": int(dropped_count),
            }
            for episode_id, frame_idx, original_length, observed_length, dropped_count in zip(
                batch["episode_ids"],
                batch["end_frame_indices"],
                batch["original_lengths"],
                batch["lengths"].tolist(),
                batch["dropped_counts"],
            )
        )
    return labels_all, predictions_all, identities
