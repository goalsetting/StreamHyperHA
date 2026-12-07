"""Shared MH-GRU backbone; all event operations are incidence linear."""
from __future__ import annotations

import torch
from torch import nn

STAT_DIM = 6
TIME_DIM = 9


def time_encoding(delta_t: torch.Tensor) -> torch.Tensor:
    """Fixed log/Fourier encoding of strictly pre-event time gaps."""
    log_delta = torch.log1p(delta_t.float().clamp_min(0)).unsqueeze(-1)
    frequencies = torch.tensor(
        [0.25, 0.5, 1.0, 2.0], device=delta_t.device, dtype=log_delta.dtype
    ).view(1, -1)
    phase = log_delta * frequencies
    return torch.cat((log_delta, torch.sin(phase), torch.cos(phase)), dim=-1)


class MHGRUBackbone(nn.Module):
    """Pre-event classifier and mean-event GRU used by every variant."""

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int,
        num_features: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.input_projection = nn.Linear(num_features + hidden_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(dropout)
        self.memory_cell = nn.GRUCell(hidden_dim, hidden_dim)
        self.mean_message = nn.Linear(hidden_dim + TIME_DIM, hidden_dim)

    def encode(self, stats: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        return self.input_norm(self.input_projection(torch.cat((stats, memory), dim=-1)))
