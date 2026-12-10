"""E1 (docs/10_E1설계_사전고정.md §1): nonlinear single-frame baseline SF-MLP.

  sf_mlp   last feature of the window z (2560) -> Linear(2560, 64) -> 1.7159 tanh(0.666 x) -> Dropout(0.3)
           -> Linear(64, 2). Width and activation are those of the CfC/CfC-pure backbone (ncps LeCun tanh,
           64 units); the first Linear weight is xavier-uniform initialised as in ncps CfCCell.init_weights, the
           biases and the output Linear keep the PyTorch default (as the SF and CfC-pure heads). Δt and the other
           frames of the window are not used. 164,034 parameters.

With h0 = 0 and Δt = 0, CfC-pure computes h = A * (1 - W_f B(z) - b_f), which together with its linear read-out
is the same function family (an affine map of B(z)); docs/09 A1.

Every other model name is delegated to models_j.build_model_j unchanged.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

import jcommon  # noqa: F401  (puts the thesis v2 modules on sys.path before models_j imports them)
from models_j import build_model_j

E1_NAMES = ('sf_mlp',)
SF_MLP_UNITS = 64


class LeCunTanh(nn.Module):
    def forward(self, x):
        return 1.7159 * torch.tanh(0.666 * x)


class SFMLPClassifier(nn.Module):
    def __init__(self, input_size, units=SF_MLP_UNITS, num_classes=2, dropout=0.3):
        super().__init__()
        self.hidden = nn.Linear(input_size, units)
        nn.init.xavier_uniform_(self.hidden.weight)
        self.act = LeCunTanh()
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(units, num_classes))

    def forward(self, features, delta_t, lengths):
        del delta_t
        rows = torch.arange(features.shape[0], device=features.device)
        last = features[rows, lengths.to(features.device) - 1]
        return self.head(self.act(self.hidden(last)))


def build_model_e1(model_name: str, *, input_size: int, model_config: dict[str, Any], delta_t_mean: float,
                   delta_t_std: float) -> nn.Module:
    if model_name == 'sf_mlp':
        return SFMLPClassifier(input_size, units=int(model_config['cfc_backbone_units']),
                               dropout=float(model_config['dropout']))
    return build_model_j(model_name, input_size=input_size, model_config=model_config,
                         delta_t_mean=delta_t_mean, delta_t_std=delta_t_std)
