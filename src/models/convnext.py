import torch.nn as nn
from torchvision.models import convnext_tiny


def build_convnext_tiny(num_classes: int = 100, pretrained: bool = False):
    """
    Build ConvNeXt-Tiny for ImageNet-100 classification.
    Main experiment uses pretrained=False for fair comparison with ResNet-18 and CoSNet-A0.
    """
    if pretrained:
        raise ValueError(
            "Use pretrained=False for the main experiment unless explicitly stated in the report."
        )

    model = convnext_tiny(weights=None)

    # torchvision ConvNeXt classifier:
    # Sequential(LayerNorm2d, Flatten, Linear)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)

    return model