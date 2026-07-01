"""Physical-range MLP models for lower-mouth inverse mapping v2."""

from __future__ import annotations

import torch
from torch import nn

ARCHITECTURES: dict[str, tuple[int, ...]] = {
    "base": (128, 128, 64),
    "wide": (256, 256, 128),
}


class PhysicalRangeMLP(nn.Module):
    """Map adapter BS targets to normalized motor deltas inside feasible bounds."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: tuple[int, ...],
        dropout: float = 0.0,
        output_lower: list[float] | tuple[float, ...] | torch.Tensor | None = None,
        output_upper: list[float] | tuple[float, ...] | torch.Tensor | None = None,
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
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(current, output_dim)
        if output_lower is None:
            output_lower = [-1.0] * output_dim
        if output_upper is None:
            output_upper = [1.0] * output_dim
        lower = torch.as_tensor(output_lower, dtype=torch.float32)
        upper = torch.as_tensor(output_upper, dtype=torch.float32)
        if lower.numel() != output_dim or upper.numel() != output_dim:
            raise ValueError("output bounds must match output_dim")
        self.register_buffer("output_lower", lower.reshape(1, -1))
        self.register_buffer("output_upper", upper.reshape(1, -1))
        self._init_one_sided_bias()

    def _init_one_sided_bias(self) -> None:
        with torch.no_grad():
            lower = self.output_lower.reshape(-1)
            upper = self.output_upper.reshape(-1)
            bias = torch.zeros_like(self.head.bias)
            bias[(lower >= 0.0) & (upper > 0.0)] = 0.08
            bias[(lower < 0.0) & (upper <= 0.0)] = -0.08
            self.head.bias.copy_(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.head(self.body(x)))
        lower = self.output_lower.to(device=z.device, dtype=z.dtype)
        upper = self.output_upper.to(device=z.device, dtype=z.dtype)
        pos_only = (lower >= 0.0) & (upper > 0.0)
        neg_only = (lower < 0.0) & (upper <= 0.0)
        bidir = ~(pos_only | neg_only)
        out = torch.zeros_like(z)
        if torch.any(pos_only):
            out = torch.where(pos_only, upper * torch.relu(z), out)
        if torch.any(neg_only):
            out = torch.where(neg_only, -torch.abs(lower) * torch.relu(-z), out)
        if torch.any(bidir):
            scale = torch.maximum(torch.abs(lower), torch.abs(upper))
            out = torch.where(bidir, scale * z, out)
        return torch.minimum(torch.maximum(out, lower), upper)


def build_model(
    arch: str,
    input_dim: int,
    output_dim: int,
    dropout: float = 0.0,
    output_lower: list[float] | tuple[float, ...] | torch.Tensor | None = None,
    output_upper: list[float] | tuple[float, ...] | torch.Tensor | None = None,
) -> PhysicalRangeMLP:
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown arch={arch!r}; available={sorted(ARCHITECTURES)}")
    return PhysicalRangeMLP(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_sizes=ARCHITECTURES[arch],
        dropout=dropout,
        output_lower=output_lower,
        output_upper=output_upper,
    )
