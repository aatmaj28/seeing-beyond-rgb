"""A small ResNet-style CNN for 64 x 64 EuroSAT patches.

The first convolution takes `in_channels`, so the same architecture works for
every input mode: rgb (3 channels), all (13) and rgb_idx (6).

Layout:
    stem    3x3 conv (32 filters) -> BN -> ReLU                    64 x 64
    stage 1 2 basic blocks, 32 channels                            64 x 64
    stage 2 2 basic blocks, 64 channels  (first block stride 2)    32 x 32
    stage 3 2 basic blocks, 128 channels (first block stride 2)    16 x 16
    stage 4 2 basic blocks, 256 channels (first block stride 2)     8 x 8
    head    global average pooling -> dropout 0.3 -> linear (10 classes)

About 2.8M parameters.
"""

import torch
from torch import nn


class BasicBlock(nn.Module):
    """Two 3x3 conv layers with a residual (skip) connection, as in ResNet-18."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # When the block changes resolution or width, project the input with a
        # 1x1 conv so it can be added to the block output.
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class SmallResNet(nn.Module):
    """ResNet-style classifier for 64 x 64 multispectral images.

    Args:
        in_channels: number of input channels (3, 13 or 6 depending on the mode).
        num_classes: number of output classes (10 for EuroSAT).
        widths: channel width of each of the 4 stages.
        blocks_per_stage: number of basic blocks in each stage.
        dropout: dropout probability before the final linear layer.
    """

    def __init__(self, in_channels, num_classes=10, widths=(32, 64, 128, 256),
                 blocks_per_stage=2, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, widths[0], 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
        )

        stages = []
        prev = widths[0]
        for i, width in enumerate(widths):
            stride = 1 if i == 0 else 2  # downsample at the start of stages 2-4
            blocks = [BasicBlock(prev, width, stride)]
            blocks += [BasicBlock(width, width) for _ in range(blocks_per_stage - 1)]
            stages.append(nn.Sequential(*blocks))
            prev = width
        self.stages = nn.Sequential(*stages)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(prev, num_classes)
        self._init_weights()

    def _init_weights(self):
        """He (Kaiming) init for convolutions, standard init for BatchNorm."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.stages(x)
        x = torch.flatten(self.pool(x), 1)
        return self.fc(self.dropout(x))


def count_parameters(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for channels in (3, 13, 6):
        net = SmallResNet(channels)
        out = net(torch.zeros(2, channels, 64, 64))
        print(f"in_channels={channels:2d}: params={count_parameters(net):,}, output {tuple(out.shape)}")
