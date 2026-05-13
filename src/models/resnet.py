import torch.nn as nn
from torchvision.models import resnet18


# Build ResNet-18 for ImageNet-100
def build_resnet18(num_classes=100, pretrained=False):
    if pretrained:
        raise ValueError("No pretrained weights in this experiment.")

    model = resnet18(weights=None)

    # Change output from 1000 to 100 classes
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model