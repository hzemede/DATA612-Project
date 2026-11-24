"""The improved transformer: three additions on top of model.py, each switchable.

The original model (model.py) blends the target sensor and its neighbours into
one vector per time step before attention starts, so attention runs over time
only and the model cannot choose to ignore a neighbour. It also has no idea
what time of day or day of week it is, and it predicts the absolute speed
rather than the change from the current one.

The three additions, adapted from TrafFormer (Tedjopurnomo, Choudhury and Qin,
arXiv:2302.12388, 2023), which used the same dataset:

  shortcut        the output is added to the last real reading of the target
                  sensor, so the network predicts the change from now. This is
                  the residual connection in TrafFormer's Figure 1b.
  time_embedding  learned embeddings for time of day (288 five-minute slots)
                  and day of week (7), added to every input step. TrafFormer's
                  ablation found these worth more than any other component.
  spatial_tokens  one token per (sensor, time step) instead of one per time
                  step, with a learned sensor embedding, so attention runs over
                  sensors and time together. This is TrafFormer's
                  spatio-temporal multi-head attention. With it, the model can
                  attend to one neighbour and ignore another.

All three default to on. ablation.py switches them on one at a time. With all
three off, this is the original model, so the ablation starts from the numbers
already in the README.

The two arms stay comparable: with spatial_tokens, the target-only arm and the
neighbour arm differ only in the sensor embedding table, which is
(k * d_model) parameters, 320 at the defaults.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import INPUT_STEPS, SAMPLING_MINUTES, Split
from model import PositionalEncoding

SLOTS_PER_DAY = 24 * 60 // SAMPLING_MINUTES      # 288


def time_features(split: Split) -> tuple[torch.Tensor, torch.Tensor]:
    """Time-of-day slot and day-of-week for every input step of every window.

    x_ts holds the timestamp of the first input step; the other eleven follow
    at five-minute intervals. Returns two (n, 12) long tensors.
    """
    minutes = split.x_ts.astype("datetime64[m]").astype(np.int64)
    steps = minutes[:, None] + SAMPLING_MINUTES * np.arange(INPUT_STEPS)[None, :]
    tod = (steps % (24 * 60)) // SAMPLING_MINUTES
    dow = (steps // (24 * 60) + 3) % 7                # 1970-01-01 was a Thursday
    return torch.from_numpy(tod).long(), torch.from_numpy(dow).long()


class TrafficTransformerV2(nn.Module):
    """Encoder-only transformer, 12 steps in, 12 steps out, with the additions above.

    Input x is (batch, 12, 2 * n_sensors): the standardized readings of every
    sensor followed by their masks, exactly as train_multi.tensors builds it.
    The target sensor is channel 0.
    """

    def __init__(self, n_sensors: int, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, dim_feedforward: int = 128, dropout: float = 0.1,
                 output_steps: int = 12, time_embedding: bool = True,
                 shortcut: bool = True, spatial_tokens: bool = True):
        super().__init__()
        self.n_sensors = n_sensors
        self.d_model = d_model
        self.time_embedding = time_embedding
        self.shortcut = shortcut
        self.spatial_tokens = spatial_tokens

        if spatial_tokens:
            self.input_projection = nn.Linear(2, d_model)          # [value, mask]
            self.sensor_embedding = nn.Embedding(n_sensors, d_model)
        else:
            self.input_projection = nn.Linear(2 * n_sensors, d_model)
        self.positional = PositionalEncoding(d_model)
        if time_embedding:
            self.tod_embedding = nn.Embedding(SLOTS_PER_DAY, d_model)
            self.dow_embedding = nn.Embedding(7, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(d_model * INPUT_STEPS, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_steps),
        )

    def _anchor(self, values: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        """The last real reading of the target sensor, or 0 (the mean) if none."""
        B, T = values.shape
        pos = torch.arange(T, device=values.device).expand(B, T)
        last = torch.where(masks > 0.5, pos, torch.full_like(pos, -1)).max(dim=1).values
        picked = values.gather(1, last.clamp(min=0).unsqueeze(1)).squeeze(1)
        return torch.where(last >= 0, picked, torch.zeros_like(picked))

    def forward(self, x: torch.Tensor, tod: torch.Tensor | None = None,
                dow: torch.Tensor | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        S = self.n_sensors
        values, masks = x[..., :S], x[..., S:]

        time_term = 0
        if self.time_embedding:
            time_term = self.tod_embedding(tod) + self.dow_embedding(dow)   # (B, T, d)

        if self.spatial_tokens:
            tokens = torch.stack([values, masks], dim=-1)                   # (B, T, S, 2)
            h = self.input_projection(tokens)                                # (B, T, S, d)
            h = h + self.positional.pe[:, :T].unsqueeze(2)
            h = h + self.sensor_embedding.weight[:S][None, None]
            if self.time_embedding:
                h = h + time_term.unsqueeze(2)
            h = self.encoder(h.reshape(B, T * S, self.d_model))
            h = h.reshape(B, T, S, self.d_model)[:, :, 0]                   # target tokens
        else:
            h = self.positional(self.input_projection(x))
            if self.time_embedding:
                h = h + time_term
            h = self.encoder(h)

        out = self.head(h)
        if self.shortcut:
            out = out + self._anchor(values[..., 0], masks[..., 0]).unsqueeze(1)
        return out

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
