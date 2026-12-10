from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from ncps.torch import CfCCell
from torch.nn.utils.rnn import pack_padded_sequence


MODEL_NAMES = ("single_frame", "lstm", "lstm_dt", "cfc")


class SingleFrameClassifier(nn.Module):
    def __init__(self, input_size: int, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(input_size, num_classes))

    def forward(
        self, features: torch.Tensor, delta_t: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        del delta_t
        rows = torch.arange(features.shape[0], device=features.device)
        last = features[rows, lengths.to(features.device) - 1]
        return self.head(last)


class LSTMClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        num_classes: int = 2,
        dropout: float = 0.3,
        include_delta_t: bool = False,
        delta_t_mean: float = 0.1,
        delta_t_std: float = 0.01,
    ):
        super().__init__()
        self.include_delta_t = include_delta_t
        self.register_buffer("delta_t_mean", torch.tensor(float(delta_t_mean)))
        self.register_buffer("delta_t_std", torch.tensor(max(float(delta_t_std), 1e-6)))
        self.lstm = nn.LSTM(
            input_size=input_size + int(include_delta_t),
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_classes))

    def forward(
        self, features: torch.Tensor, delta_t: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        if self.include_delta_t:
            normalized = (delta_t - self.delta_t_mean) / self.delta_t_std
            inputs = torch.cat((features, normalized.unsqueeze(-1)), dim=-1)
        else:
            inputs = features
        packed = pack_padded_sequence(
            inputs, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        return self.head(hidden[-1])


class CfCTimespanClassifier(nn.Module):
    """CfC sequence classifier with batched Δt kept at shape (B, 1).

    ncps 0.0.2 sequence-level CfC squeezes a (B,T) timespan slice to (B,),
    which cannot broadcast against (B,H) for B>1. Calling the public CfCCell
    explicitly also lets us mask right-padded samples correctly.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_classes: int = 2,
        dropout: float = 0.3,
        backbone_units: int = 64,
        backbone_layers: int = 1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = CfCCell(
            input_size=input_size,
            hidden_size=hidden_size,
            backbone_units=backbone_units,
            backbone_layers=backbone_layers,
            backbone_dropout=dropout,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_classes))

    def forward(
        self, features: torch.Tensor, delta_t: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = features.shape
        hidden = torch.zeros(
            batch_size, self.hidden_size, dtype=features.dtype, device=features.device
        )
        lengths = lengths.to(features.device)
        for step in range(sequence_length):
            timespan = delta_t[:, step:step + 1].to(dtype=features.dtype)
            candidate, _ = self.cell(features[:, step], hidden, timespan)
            active = (step < lengths).unsqueeze(1)
            hidden = torch.where(active, candidate, hidden)
        return self.head(hidden)


def build_model(
    model_name: str,
    *,
    input_size: int,
    model_config: dict[str, Any],
    delta_t_mean: float,
    delta_t_std: float,
) -> nn.Module:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_name!r}; choose from {MODEL_NAMES}")
    common = {
        "input_size": input_size,
        "dropout": float(model_config["dropout"]),
    }
    if model_name == "single_frame":
        return SingleFrameClassifier(**common)
    if model_name in {"lstm", "lstm_dt"}:
        return LSTMClassifier(
            **common,
            hidden_size=int(model_config["hidden_size"]),
            num_layers=int(model_config["num_layers"]),
            include_delta_t=model_name == "lstm_dt",
            delta_t_mean=delta_t_mean,
            delta_t_std=delta_t_std,
        )
    return CfCTimespanClassifier(
        **common,
        hidden_size=int(model_config["hidden_size"]),
        backbone_units=int(model_config["cfc_backbone_units"]),
        backbone_layers=int(model_config["cfc_backbone_layers"]),
    )


def parameter_counts(model: nn.Module) -> dict[str, int]:
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }

