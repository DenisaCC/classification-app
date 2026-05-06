import torch.nn as nn
from torchvision import models


class SimpleCNN(nn.Module):
    """CNN simplu construit de la zero pentru clasificare MRI."""

    def __init__(self, num_classes: int):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.fc = nn.Sequential(
            nn.Linear(32 * 56 * 56, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def get_simple_cnn(num_classes: int) -> nn.Module:
    return SimpleCNN(num_classes=num_classes)


def get_resnet18(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def get_efficientnet_b0(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(model.classifier[1].in_features, num_classes),
    )

    return model


def build_model(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    model_name = model_name.lower()

    if model_name == "simple_cnn":
        return get_simple_cnn(num_classes=num_classes)

    if model_name == "resnet18":
        return get_resnet18(num_classes=num_classes, pretrained=pretrained)

    if model_name == "efficientnet_b0":
        return get_efficientnet_b0(num_classes=num_classes, pretrained=pretrained)

    raise ValueError(f"Model necunoscut: {model_name}")