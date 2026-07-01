"""PyTorch MLP architectures for lower inverse mapping."""

from __future__ import annotations

import torch
from torch import nn


ARCHITECTURES: dict[str, tuple[int, ...]] = {
    "base": (128, 128, 64),
    "wide": (256, 256, 128),
}


class PseudoInverseMLP(nn.Module):
    """Map robot-reachable BS delta targets to normalized motor deltas."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: tuple[int, ...],
        dropout: float = 0.0,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        current = input_dim
        for hidden in hidden_sizes:
            layers.append(nn.Linear(current, hidden))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            current = hidden
        layers.append(nn.Linear(current, output_dim))
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(arch: str, input_dim: int, output_dim: int, dropout: float = 0.0) -> PseudoInverseMLP:
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown arch={arch!r}; available={sorted(ARCHITECTURES)}")
    return PseudoInverseMLP(input_dim, output_dim, ARCHITECTURES[arch], dropout=dropout)

