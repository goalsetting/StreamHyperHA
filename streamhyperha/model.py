"""StreamHyperHA LP, HP, and Dual models with optional causal event gates."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import MHGRUBackbone, STAT_DIM, time_encoding
from .cache import normalized_hypergraph_response

VARIANTS = ("lp", "hp", "dual")


class LocalSignalProjection(nn.Module):
    """Project six causal structural statistics and pre-event memory."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.feature_projection = nn.Linear(STAT_DIM, hidden_dim, bias=False)
        self.memory_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, stats: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        if stats.shape[-1] != STAT_DIM:
            raise ValueError("The local adapter accepts exactly six causal statistics")
        return self.feature_projection(stats) + self.memory_projection(memory)


class EventGatedBandAdapter(nn.Module):
    """Sparse normalized low/high responses on a strict-past local hypergraph.

    ``variant`` selects LP, HP, or their complementary Dual form. With
    ``event_gate=True``, centered multiplicative gates modulate each active
    branch. The last gate layer is zero initialized, so every gate starts at
    0.5 and Dual starts exactly at the ungated signed-band model.
    """

    def __init__(self, hidden_dim: int, variant: str = "dual", event_gate: bool = True) -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.hidden_dim = hidden_dim
        self.variant = variant
        self.event_gate = bool(event_gate)
        self.signal_projection = LocalSignalProjection(hidden_dim)
        if variant in {"lp", "dual"}:
            self.low_projection = nn.Linear(hidden_dim, hidden_dim)
            self.alpha_low = nn.Parameter(torch.zeros(1))
        if variant in {"hp", "dual"}:
            self.high_projection = nn.Linear(hidden_dim, hidden_dim)
            self.alpha_high = nn.Parameter(torch.zeros(1))
        if self.event_gate:
            self.state_gate = nn.Sequential(
                nn.Linear(7, 16), nn.Tanh(), nn.Linear(16, 2),
            )
            nn.init.zeros_(self.state_gate[-1].weight)
            nn.init.zeros_(self.state_gate[-1].bias)

    @property
    def uses_regime_state(self) -> bool:
        return self.event_gate

    def alpha_values(self) -> dict[str, float]:
        result = {}
        for name in ("alpha_low", "alpha_high"):
            if hasattr(self, name):
                result[name] = float(getattr(self, name).detach().cpu())
        return result

    def forward(
        self,
        graph: dict,
        stats: torch.Tensor,
        memory: torch.Tensor,
        regime_state: torch.Tensor,
    ) -> dict[str, torch.Tensor | None]:
        signal = self.signal_projection(stats, memory)
        low, high = normalized_hypergraph_response(
            signal,
            graph["incidence_nodes"],
            graph["incidence_edges"],
            graph["edge_sizes"],
            graph["edge_weights"],
            len(signal),
            len(graph["edge_sizes"]),
        )
        current = graph["current_positions"]
        low_current, high_current = low[current], high[current]

        # Event-local high-frequency energy is computed without a dense matrix.
        event_count = graph["event_count"]
        numerator = signal.new_zeros(event_count)
        denominator = signal.new_zeros(event_count)
        numerator.index_add_(0, graph["local_node_events"], high.square().sum(dim=-1))
        denominator.index_add_(0, graph["local_node_events"], signal.square().sum(dim=-1))
        energy = numerator / denominator.clamp_min(torch.finfo(signal.dtype).eps)

        gates = None
        if self.event_gate:
            agreement = F.cosine_similarity(signal[current], low_current, dim=-1, eps=1e-8)
            local_energy = energy[graph["local_node_events"][current]]
            state = regime_state.unsqueeze(0).expand(len(current), -1)
            gate_input = torch.cat(
                (local_energy.unsqueeze(-1), agreement.unsqueeze(-1), state), dim=-1
            )
            gates = torch.sigmoid(self.state_gate(gate_input))

        zero = signal.sum() * 0.0
        low_message, high_message = zero, zero
        if self.variant in {"lp", "dual"}:
            low_branch = self.low_projection(low_current)
            if gates is not None:
                low_branch = (2.0 * gates[:, 0:1]) * low_branch
            low_message = self.alpha_low * low_branch
        if self.variant in {"hp", "dual"}:
            high_branch = self.high_projection(high_current)
            if gates is not None:
                high_branch = (2.0 * gates[:, 1:2]) * high_branch
            high_message = self.alpha_high * high_branch
        return {
            "message": low_message + high_message,
            "energy": energy,
            "low_norm": low_message.detach().square().sum(dim=-1).sqrt(),
            "high_norm": high_message.detach().square().sum(dim=-1).sqrt(),
            "gate": gates,
        }


class StreamHyperHA(MHGRUBackbone):
    """Final model with a shared pre-event classifier and causal band adapter."""

    def __init__(
        self,
        num_classes: int,
        hidden_dim: int = 64,
        num_features: int | None = None,
        dropout: float = 0.2,
        variant: str = "dual",
        event_gate: bool = True,
    ) -> None:
        # The causal engine appends one label-history distribution per class.
        num_features = STAT_DIM + num_classes if num_features is None else num_features
        super().__init__(num_classes, hidden_dim, num_features, dropout)
        self.variant = variant
        self.event_gate = bool(event_gate)
        self.adapter = EventGatedBandAdapter(hidden_dim, variant, event_gate)

    def alpha_values(self) -> dict[str, float]:
        return self.adapter.alpha_values()

    def forward(
        self,
        stats: torch.Tensor,
        old_memory: torch.Tensor,
        incidence_events: torch.Tensor,
        event_sizes: torch.Tensor,
        active_inverse: torch.Tensor,
        active_counts: torch.Tensor,
        delta_t: torch.Tensor,
        local_graph: dict,
        local_stats: torch.Tensor,
        local_memory: torch.Tensor,
        regime_state: torch.Tensor,
    ) -> dict[str, torch.Tensor | None]:
        hidden = self.encode(stats, old_memory)
        logits = self.classifier(self.dropout(hidden))
        incidence_hidden = hidden[active_inverse]
        event_sums = hidden.new_zeros((len(event_sizes), self.hidden_dim))
        event_sums.index_add_(0, incidence_events, incidence_hidden)
        context = (
            event_sums[incidence_events] - incidence_hidden
        ) / (event_sizes[incidence_events] - 1).float().unsqueeze(-1)
        time_incidence = time_encoding(delta_t)[active_inverse]
        base_message = self.mean_message(torch.cat((context, time_incidence), dim=-1))
        adapted = self.adapter(local_graph, local_stats, local_memory, regime_state)
        incidence_message = base_message + adapted["message"]
        scale = torch.rsqrt((event_sizes[incidence_events] - 1).float()).unsqueeze(-1)
        incidence_message = self.dropout(incidence_message) * scale
        active_message = hidden.new_zeros((len(active_counts), self.hidden_dim))
        active_message.index_add_(0, active_inverse, incidence_message)
        active_message = active_message / active_counts.float().unsqueeze(-1)
        return {
            "logits": logits,
            "new_memory": self.memory_cell(active_message, old_memory),
            "energy": adapted["energy"],
            "base_norm": base_message.detach().square().sum(dim=-1).sqrt(),
            "low_norm": adapted["low_norm"],
            "high_norm": adapted["high_norm"],
            "gate": adapted["gate"],
        }
