import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Bloc de două convoluții consecutive:
    Conv2d -> BatchNorm -> ReLU -> Conv2d -> BatchNorm -> ReLU

    Este blocul de bază folosit în U-Net.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.double_conv = nn.Sequential(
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
        return self.double_conv(x)


class Down(nn.Module):
    """
    Bloc de downsampling:
    MaxPool2d -> DoubleConv

    Reduce rezoluția spațială la jumătate și crește numărul de canale.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.down = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.down(x)


class AttentionBlock(nn.Module):
    """
    Attention Gate pentru skip connections.

    Primește:
    - g: semnalul din decoder, adică informația mai profundă, mai semantică
    - x: feature map-ul din encoder, adică skip connection-ul

    Returnează:
    - x ponderat cu o mască de atenție, astfel încât modelul să păstreze
      mai mult informațiile relevante pentru segmentarea tumorii.
    """

    def __init__(self, gate_channels, skip_channels, inter_channels):
        super().__init__()

        self.W_g = nn.Sequential(
            nn.Conv2d(
                gate_channels,
                inter_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.BatchNorm2d(inter_channels),
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(
                skip_channels,
                inter_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.BatchNorm2d(inter_channels),
        )

        self.psi = nn.Sequential(
            nn.Conv2d(
                inter_channels,
                1,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.Sigmoid(),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        # Dacă dimensiunile spațiale diferă ușor, le aliniem.
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(
                g,
                size=x.shape[2:],
                mode="bilinear",
                align_corners=False,
            )

        g1 = self.W_g(g)
        x1 = self.W_x(x)

        attention = self.relu(g1 + x1)
        attention = self.psi(attention)

        return x * attention


class UpAttention(nn.Module):
    """
    Bloc de upsampling cu Attention Gate.

    Pași:
    1. crește rezoluția feature map-ului din decoder;
    2. aplică attention pe skip connection-ul din encoder;
    3. concatenează decoder + skip ponderat;
    4. aplică DoubleConv.
    """

    def __init__(self, decoder_channels, skip_channels, out_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            decoder_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )

        self.attention = AttentionBlock(
            gate_channels=out_channels,
            skip_channels=skip_channels,
            inter_channels=out_channels // 2,
        )

        self.conv = DoubleConv(
            in_channels=out_channels + skip_channels,
            out_channels=out_channels,
        )

    def forward(self, decoder_feature, encoder_feature):
        decoder_feature = self.up(decoder_feature)

        encoder_feature = self.attention(
            g=decoder_feature,
            x=encoder_feature,
        )

        if decoder_feature.shape[2:] != encoder_feature.shape[2:]:
            decoder_feature = F.interpolate(
                decoder_feature,
                size=encoder_feature.shape[2:],
                mode="bilinear",
                align_corners=False,
            )

        x = torch.cat([encoder_feature, decoder_feature], dim=1)
        return self.conv(x)


class AttentionUNet(nn.Module):
    """
    Attention U-Net pentru segmentare binară.

    Input:
    - imagine RGB: [B, 3, H, W]

    Output:
    - mască brută/logits: [B, 1, H, W]

    Important:
    - NU aplicăm sigmoid aici.
    - Sigmoid se aplică în evaluare/predicție:
      torch.sigmoid(outputs)
    """

    def __init__(self, in_channels=3, out_channels=1, base_channels=32):
        super().__init__()

        self.inc = DoubleConv(in_channels, base_channels)

        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 16)

        self.dropout = nn.Dropout2d(p=0.2)

        self.up1 = UpAttention(
            decoder_channels=base_channels * 16,
            skip_channels=base_channels * 8,
            out_channels=base_channels * 8,
        )

        self.up2 = UpAttention(
            decoder_channels=base_channels * 8,
            skip_channels=base_channels * 4,
            out_channels=base_channels * 4,
        )

        self.up3 = UpAttention(
            decoder_channels=base_channels * 4,
            skip_channels=base_channels * 2,
            out_channels=base_channels * 2,
        )

        self.up4 = UpAttention(
            decoder_channels=base_channels * 2,
            skip_channels=base_channels,
            out_channels=base_channels,
        )

        self.outc = nn.Conv2d(
            base_channels,
            out_channels,
            kernel_size=1,
        )

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)       # [B, 32, 224, 224]
        x2 = self.down1(x1)    # [B, 64, 112, 112]
        x3 = self.down2(x2)    # [B, 128, 56, 56]
        x4 = self.down3(x3)    # [B, 256, 28, 28]
        x5 = self.down4(x4)    # [B, 512, 14, 14]

        x5 = self.dropout(x5)

        # Decoder cu Attention Gates
        x = self.up1(x5, x4)   # [B, 256, 28, 28]
        x = self.up2(x, x3)    # [B, 128, 56, 56]
        x = self.up3(x, x2)    # [B, 64, 112, 112]
        x = self.up4(x, x1)    # [B, 32, 224, 224]

        logits = self.outc(x)  # [B, 1, 224, 224]

        return logits


if __name__ == "__main__":
    model = AttentionUNet(in_channels=3, out_channels=1, base_channels=32)

    x = torch.randn(2, 3, 224, 224)
    y = model(x)

    print("Input shape: ", x.shape)
    print("Output shape:", y.shape)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Parametri totali:      {total_params:,}")
    print(f"Parametri antrenabili: {trainable_params:,}")