from .cosnet import build_cosnet_a0
from .resnet import build_resnet18


def build_model(model_name, num_classes=100, pretrained=False):
    #Build model by name.
    model_name = model_name.lower()
    # CoSNet-A0: no pretrained weights
    if model_name == "cosnet_a0":
        if pretrained:
            raise ValueError("CoSNet-A0 does not have pretrained weights here.")
        return build_cosnet_a0(num_classes=num_classes)
    # ResNet-18
    if model_name == "resnet18":
        return build_resnet18(
            num_classes=num_classes,
            pretrained=pretrained,
        )

    raise ValueError(f"Unknown model name: {model_name}")