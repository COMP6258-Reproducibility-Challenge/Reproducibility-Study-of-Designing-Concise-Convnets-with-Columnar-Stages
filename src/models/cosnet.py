import torch
import torch.nn as nn


# Conv + BN + activation block
class ConvBNAct(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=None,
        groups=1,
        activation=True,
    ):
        super().__init__()

        if padding is None:
            padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True) if activation else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


# Repeat input channels N times for each column
class InputReplication(nn.Module):

    def __init__(self, repeats):
        super().__init__()
        self.repeats = repeats

    def forward(self, x):
        return x.repeat(1, self.repeats, 1, 1)


# CoSNet block: squeeze -> replicate -> grouped convs -> fuse + shortcut
class CoSNetUnit(nn.Module):

    def __init__(
        self,
        in_channels,
        squeeze_channels,
        out_channels,
        num_columns=4,
        kernels_per_column=32,
        depth=3,
        stride=1,
    ):
        super().__init__()

        # Downsample if needed
        self.downsample = nn.AvgPool2d(3, stride=stride, padding=1) if stride > 1 else nn.Identity()

        self.squeeze = ConvBNAct(in_channels, squeeze_channels, kernel_size=1, padding=0)
        self.input_replication = InputReplication(repeats=num_columns)

        grouped_in = squeeze_channels * num_columns
        grouped_out = kernels_per_column * num_columns

        # Grouped convs across columns
        layers = []
        for i in range(depth):
            layers.append(ConvBNAct(
                in_channels=grouped_in if i == 0 else grouped_out,
                out_channels=grouped_out,
                kernel_size=3,
                groups=num_columns,
            ))
        self.column_convs = nn.Sequential(*layers)

        self.fuse = ConvBNAct(grouped_out, out_channels, kernel_size=1, padding=0, activation=False)

        # Shortcut to match output shape
        self.projection = nn.Sequential(
            self.downsample,
            ConvBNAct(in_channels, out_channels, kernel_size=1, padding=0, activation=False),
        )

        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.projection(x)

        x = self.downsample(x)
        x = self.squeeze(x)
        x = self.input_replication(x)
        x = self.column_convs(x)
        x = self.fuse(x)

        return self.act(x + identity)


# CoSNet-A0: output shape [B, num_classes]
class CoSNetA0(nn.Module):

    def __init__(self, num_classes=100):
        super().__init__()

        # Stem: 3x3 conv + maxpool
        self.stem = nn.Sequential(
            ConvBNAct(3, 64, kernel_size=3, stride=2),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        self.stage2 = CoSNetUnit(64,   64,  256,  num_columns=4, kernels_per_column=16,  depth=3, stride=1)
        self.stage3 = CoSNetUnit(256,  128, 512,  num_columns=4, kernels_per_column=32,  depth=4, stride=2)
        self.stage4 = CoSNetUnit(512,  256, 1024, num_columns=4, kernels_per_column=64,  depth=6, stride=2)
        self.stage5 = CoSNetUnit(1024, 512, 2048, num_columns=4, kernels_per_column=128, depth=3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# Build CoSNet-A0
def build_cosnet_a0(num_classes=100):
    return CoSNetA0(num_classes=num_classes)


if __name__ == "__main__":
    model = build_cosnet_a0(num_classes=100)
    output = model(torch.randn(2, 3, 224, 224))
    print("Output shape:", output.shape)