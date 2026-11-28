"""Journal X2/X3 models: recurrent cells in which Δt acts structurally, plus a Δt-only control.

The four thesis models are built by v2 `models.build_model` unchanged (same constructor, same RNG use), so
existing checkpoints load and retrain identically. New models:

  cfc_pure   ncps CfCCell(mode='pure'): h = A - A*exp(-Δt*(|w_tau| + |f|))*f, i.e. Δt sets the decay directly
  ltc        ncps LTCCell (Liquid Time-Constant), fully connected 128 neurons, Δt = ODE integration time
             (6 unfolds); a learned linear layer maps the 2560-d feature to 64 sensory inputs (like the CfC
             backbone of 64 units), implicit positivity constraints (softplus) so no post-step clipping is needed
  lstm_decay GRU-D / T-LSTM style: before every step h and c are multiplied by exp(-relu(W Δt + b)) (per unit)
  dt_only    LSTM that receives only the normalised Δt channel (no image features) - X3 control

Time scale (fixed before any X2/X3 training, from initialisation only):
  cfc_pure, lstm_decay  time in units of the nominal frame interval (Δt / 0.1084 s); their initial decay rates are
                        O(1) per unit, so one frame changes the state appreciably.
  ltc                   with fully connected 128 neurons the initial membrane time constant is only ~0.0226 ODE
                        units (median over real features, 5 inits), so in frame units the state would relax
                        completely within one frame (Δt-blind by construction, vanishing gradients for the time
                        scale). One nominal interval is therefore mapped to one initial time constant:
                        elapsed = (Δt / nominal) * LTC_TIME_SCALE. An elapsed time of 0 makes the ODE step
                        degenerate, so the first step of a window uses one nominal interval and later steps are
                        floored at 1 ms (raw).
Raw Δt is already clipped at 1 s by the data pipeline.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from ncps.torch import CfCCell, LTCCell
from ncps.wirings import FullyConnected

from models import MODEL_NAMES as BASE_NAMES
from models import build_model as build_base

NEW_NAMES = ('cfc_pure', 'ltc', 'lstm_decay', 'dt_only')
LTC_TIME_SCALE = 0.0226
ALL_NAMES = tuple(BASE_NAMES) + NEW_NAMES


def _masked_update(step, lengths, new, old):
    active = (step < lengths).unsqueeze(1)
    return torch.where(active, new, old)


class CfCPureClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, nominal, num_classes=2, dropout=0.3, backbone_units=64,
                 backbone_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.register_buffer('nominal', torch.tensor(float(nominal)))
        self.cell = CfCCell(input_size=input_size, hidden_size=hidden_size, mode='pure',
                            backbone_units=backbone_units, backbone_layers=backbone_layers,
                            backbone_dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_classes))

    def forward(self, features, delta_t, lengths):
        b, T, _ = features.shape
        h = torch.zeros(b, self.hidden_size, dtype=features.dtype, device=features.device)
        lengths = lengths.to(features.device)
        for t in range(T):
            ts = (delta_t[:, t:t + 1] / self.nominal).to(features.dtype)
            new, _ = self.cell(features[:, t], h, ts)
            h = _masked_update(t, lengths, new, h)
        return self.head(h)


class LTCClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, nominal, num_classes=2, dropout=0.3, sensory=64, ode_unfolds=6):
        super().__init__()
        self.hidden_size = hidden_size
        self.register_buffer('nominal', torch.tensor(float(nominal)))
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(input_size, sensory))
        self.cell = LTCCell(FullyConnected(hidden_size), in_features=sensory, ode_unfolds=ode_unfolds,
                            implicit_param_constraints=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_classes))

    def forward(self, features, delta_t, lengths):
        b, T, _ = features.shape
        h = torch.zeros(b, self.hidden_size, dtype=features.dtype, device=features.device)
        lengths = lengths.to(features.device)
        x = self.proj(features)
        out = torch.zeros_like(h)
        for t in range(T):
            if t == 0:
                el = torch.full((b, 1), LTC_TIME_SCALE, dtype=features.dtype, device=features.device)
            else:
                el = (torch.clamp(delta_t[:, t:t + 1], min=1e-3) / self.nominal * LTC_TIME_SCALE).to(features.dtype)
            o, new = self.cell(x[:, t], h, el)
            h = _masked_update(t, lengths, new, h)
            out = _masked_update(t, lengths, o, out)
        return self.head(out)


class DecayLSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, nominal, num_classes=2, dropout=0.3):
        super().__init__()
        self.hidden_size = hidden_size
        self.register_buffer('nominal', torch.tensor(float(nominal)))
        self.cell = nn.LSTMCell(input_size, hidden_size)
        self.decay_h = nn.Linear(1, hidden_size)
        self.decay_c = nn.Linear(1, hidden_size)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_classes))

    def forward(self, features, delta_t, lengths):
        b, T, _ = features.shape
        h = torch.zeros(b, self.hidden_size, dtype=features.dtype, device=features.device)
        c = torch.zeros_like(h)
        lengths = lengths.to(features.device)
        for t in range(T):
            u = (delta_t[:, t:t + 1] / self.nominal).to(features.dtype)
            hd = h * torch.exp(-torch.relu(self.decay_h(u)))
            cd = c * torch.exp(-torch.relu(self.decay_c(u)))
            hn, cn = self.cell(features[:, t], (hd, cd))
            h = _masked_update(t, lengths, hn, h)
            c = _masked_update(t, lengths, cn, c)
        return self.head(h)


class DtOnlyClassifier(nn.Module):
    def __init__(self, hidden_size, delta_t_mean, delta_t_std, num_classes=2, dropout=0.3):
        super().__init__()
        self.register_buffer('delta_t_mean', torch.tensor(float(delta_t_mean)))
        self.register_buffer('delta_t_std', torch.tensor(max(float(delta_t_std), 1e-6)))
        self.lstm = nn.LSTM(1, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_classes))

    def forward(self, features, delta_t, lengths):
        x = ((delta_t - self.delta_t_mean) / self.delta_t_std).unsqueeze(-1).to(features.dtype)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.head(h[-1])


def build_model_j(model_name: str, *, input_size: int, model_config: dict[str, Any], delta_t_mean: float,
                  delta_t_std: float) -> nn.Module:
    if model_name in BASE_NAMES:
        return build_base(model_name, input_size=input_size, model_config=model_config,
                          delta_t_mean=delta_t_mean, delta_t_std=delta_t_std)
    hid, drop = int(model_config['hidden_size']), float(model_config['dropout'])
    if model_name == 'cfc_pure':
        return CfCPureClassifier(input_size, hid, delta_t_mean, dropout=drop,
                                 backbone_units=int(model_config['cfc_backbone_units']),
                                 backbone_layers=int(model_config['cfc_backbone_layers']))
    if model_name == 'ltc':
        return LTCClassifier(input_size, hid, delta_t_mean, dropout=drop,
                             sensory=int(model_config['cfc_backbone_units']))
    if model_name == 'lstm_decay':
        return DecayLSTMClassifier(input_size, hid, delta_t_mean, dropout=drop)
    if model_name == 'dt_only':
        return DtOnlyClassifier(hid, delta_t_mean, delta_t_std, dropout=drop)
    raise ValueError(f'unknown model {model_name!r}; choose from {ALL_NAMES}')
