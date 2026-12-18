"""Apply the same small neural network to each token independently."""
from torch import nn


class FeedForward(nn.Sequential):
    def __init__(self, width):
        # Expand to 128 features, apply a nonlinear activation, then
        # return to 32 dimensions so the residual addition is possible.
        super().__init__(nn.Linear(width, 4 * width), nn.GELU(),
                         nn.Linear(4 * width, width))
