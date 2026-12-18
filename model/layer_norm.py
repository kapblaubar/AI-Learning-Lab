"""Normalize each token independently across its embedding dimensions."""
import torch
from torch import nn


class LayerNorm(nn.Module):
    def __init__(self, width, epsilon=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(width))
        self.beta = nn.Parameter(torch.zeros(width))
        self.epsilon = epsilon

    def forward(self, x, debug=False):
        # Keep the last axis so each row uses its own mean and variance.
        mean = x.mean(dim=-1, keepdim=True)
        centered = x - mean
        variance = centered.square().mean(dim=-1, keepdim=True)
        # Epsilon keeps even a constant row safe to divide by.
        normalized = centered / torch.sqrt(variance + self.epsilon)
        result = self.gamma * normalized + self.beta
        if debug:
            print("Mean", mean, "Variance", variance, "Normalized", normalized,
                  "Scaled and shifted", result)
        return result
