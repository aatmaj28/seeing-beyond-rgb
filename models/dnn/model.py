"""A fully connected network (MLP) on flattened 64 x 64 x C pixels.

Layout (C = 3, 13 or 6 input channels):
    flatten  C x 64 x 64 -> 4096 * C values
    hidden   linear 512 -> batch norm -> ReLU -> dropout 0.3
    hidden   linear 256 -> batch norm -> ReLU -> dropout 0.3
    output   linear 10

The first layer holds almost all parameters, so the size grows with C:
about 6.4M (rgb), 12.7M (rgb_idx) and 27.4M (all).
"""

import torch
from torch import nn

IMAGE_SIZE = 64


class MLP(nn.Module):
    """Fully connected classifier for flattened multispectral patches.

    Args:
        in_channels: number of input channels (3, 13 or 6 depending on the mode).
        num_classes: number of output classes (10 for EuroSAT).
        hidden: width of each hidden layer.
        dropout: dropout probability after every hidden layer.
    """

    def __init__(self, in_channels, num_classes=10, hidden=(512, 256), dropout=0.3):
        super().__init__()
        layers, prev = [], in_channels * IMAGE_SIZE * IMAGE_SIZE
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.BatchNorm1d(width), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev = width
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(torch.flatten(x, 1))


def count_parameters(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for mode, channels in (("rgb", 3), ("all", 13), ("rgb_idx", 6)):
        net = MLP(channels).eval()
        out = net(torch.zeros(2, channels, IMAGE_SIZE, IMAGE_SIZE))
        print(f"{mode:8s} in_channels={channels:2d}: params={count_parameters(net):,}, output {tuple(out.shape)}")
