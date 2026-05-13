import argparse

import torch
import torch.nn as nn
from tqdm import tqdm

from datasets import build_dataloaders
from models import build_model
from utils import AverageMeter, accuracy_top1, get_device, load_config


# Evaluate model on val data
@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for images, targets in tqdm(loader, desc="Evaluate"):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, targets)

        acc = accuracy_top1(outputs, targets)

        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc, images.size(0))

    return loss_meter.avg, acc_meter.avg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config file.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint file.")
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device()

    model = build_model(
        model_name=config["model"]["name"],
        num_classes=config["model"].get("num_classes", 100),
        pretrained=False,
    )
    model = model.to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    _, val_loader = build_dataloaders(config)

    criterion = nn.CrossEntropyLoss()

    val_loss, val_acc = evaluate(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
    )

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Top-1 Accuracy: {val_acc:.2f}")


if __name__ == "__main__":
    main()