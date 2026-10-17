"""The transformer used for both the baseline and the spatial model.

One class covers both arms of the experiment. The baseline gets a tensor with
the target sensor only; the spatial model gets the target sensor plus its five
neighbours. Everything else about the two is identical, which is what makes any
measured difference attributable to the neighbour information rather than to
some other change.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Tell the model where in the hour each step sits.

    Attention has no inherent sense of order; without this, shuffling the 12
    input steps would not change the output. The standard fixed sine and cosine
    encoding is used, so there are no extra parameters to learn.
    """

    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TrafficTransformer(nn.Module):
    """Encoder-only transformer that maps 12 steps of history to 12 steps ahead.

    Args:
        n_channels: 1 for the target sensor alone, 6 with its neighbours. If
            mask channels are appended this doubles.
        d_model: width of the internal representation.
        n_heads: how many attention heads run in parallel.
        n_layers: how many encoder blocks are stacked.
        output_steps: how many 5-minute steps to predict.
    """

    def __init__(self, n_channels: int, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, dim_feedforward: int = 128,
                 dropout: float = 0.1, output_steps: int = 12):
        super().__init__()
        self.input_projection = nn.Linear(n_channels, d_model)
        self.positional = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(d_model * 12, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_steps),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 12, channels) -> (batch, 12 predicted steps)
        h = self.input_projection(x)
        h = self.positional(h)
        h = self.encoder(h)
        return self.head(h)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def masked_mae_loss(pred: torch.Tensor, target: torch.Tensor,
                    mask: torch.Tensor) -> torch.Tensor:
    """Mean absolute error over the real readings only.

    This is the single most important line in the project. Without the mask the
    model would be trained to reproduce sensor outages stored as 0 mph, which is
    roughly a tenth of the data and is not traffic.

    MAE rather than MSE because speed data has heavy tails during congestion and
    squared error lets a handful of transitions dominate the gradient.
    """
    if mask.sum() == 0:
        return pred.sum() * 0.0
    return torch.abs(pred - target)[mask].mean()
