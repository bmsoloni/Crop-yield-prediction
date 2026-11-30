"""
Sub-Task 7A: Loss Functions
Huber (smooth L1) and MSE with optional logging.
"""

import torch
import torch.nn as nn


class HuberLoss(nn.Module):
    """
    Huber loss (smooth L1). Robust to yield outliers (drought/flood years).
    delta: threshold between L1 and L2 regime.
    """
    def __init__(self, delta: float = 1.0):
        super().__init__()
        self.loss_fn = nn.HuberLoss(delta=delta, reduction="mean")
        self.delta   = delta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(pred, target)


class MSELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.MSELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(pred, target)


def build_loss(loss_name: str = "huber", delta: float = 1.0) -> nn.Module:
    if loss_name == "huber":
        return HuberLoss(delta=delta)
    elif loss_name == "mse":
        return MSELoss()
    else:
        raise ValueError(f"Unknown loss: {loss_name}. Choose 'huber' or 'mse'.")
