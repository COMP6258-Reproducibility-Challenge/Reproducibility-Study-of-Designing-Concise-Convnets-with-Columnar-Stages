from pathlib import Path

import torch
from torchvision import datasets, transforms


# Build train and val transforms
def build_transforms(image_size=224):
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    return train_transform, val_transform


# Build ImageNet-100 train and val datasets
def build_datasets(data_root, image_size=224):
    data_root = Path(data_root)

    train_dir = data_root / "train"
    val_dir = data_root / "val"

    if not train_dir.exists():
        raise FileNotFoundError(f"Training folder not found: {train_dir}")

    if not val_dir.exists():
        raise FileNotFoundError(f"Validation folder not found: {val_dir}")

    train_transform, val_transform = build_transforms(image_size=image_size)

    train_dataset = datasets.ImageFolder(
        root=train_dir,
        transform=train_transform,
    )

    val_dataset = datasets.ImageFolder(
        root=val_dir,
        transform=val_transform,
    )

    return train_dataset, val_dataset


# Build train and val dataloaders from config
def build_dataloaders(config):
    data_config = config["data"]
    training_config = config["training"]

    train_dataset, val_dataset = build_datasets(
        data_root=data_config["root"],
        image_size=data_config.get("image_size", 224),
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=training_config.get("batch_size", 64),
        shuffle=True,
        num_workers=data_config.get("num_workers", 4),
        pin_memory=True,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=training_config.get("batch_size", 64),
        shuffle=False,
        num_workers=data_config.get("num_workers", 4),
        pin_memory=True,
    )

    return train_loader, val_loader