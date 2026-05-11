import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """
    Bloc U-Net:
    Conv2d -> BatchNorm -> ReLU -> Conv2d -> BatchNorm -> ReLU
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """
    U-Net simplu pentru segmentare binară.

    Input:
        [B, 3, 224, 224]

    Output:
        [B, 1, 224, 224]

    Important:
        Modelul returnează logits.
        Nu punem sigmoid aici.
    """

    def __init__(self, in_channels=3, out_channels=1, features=None):
        super().__init__()

        if features is None:
            features = [32, 64, 128, 256]

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.encoder_blocks = nn.ModuleList()
        self.upconvs = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()

        current_channels = in_channels

        for feature in features:
            self.encoder_blocks.append(DoubleConv(current_channels, feature))
            current_channels = feature

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        for feature in reversed(features):
            self.upconvs.append(
                nn.ConvTranspose2d(
                    feature * 2,
                    feature,
                    kernel_size=2,
                    stride=2,
                )
            )

            self.decoder_blocks.append(
                DoubleConv(feature * 2, feature)
            )

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        for encoder_block in self.encoder_blocks:
            x = encoder_block(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        skip_connections = skip_connections[::-1]

        for idx in range(len(self.upconvs)):
            x = self.upconvs[idx](x)
            skip = skip_connections[idx]

            if x.shape[2:] != skip.shape[2:]:
                x = torch.nn.functional.interpolate(
                    x,
                    size=skip.shape[2:],
                    mode="bilinear",
                    align_corners=False,
                )

            x = torch.cat((skip, x), dim=1)
            x = self.decoder_blocks[idx](x)

        return self.final_conv(x)


def build_unet():
    """
    Baseline curat.
    Nu Attention U-Net încă.
    """
    return UNet(
        in_channels=3,
        out_channels=1,
        features=[32, 64, 128, 256],
    )