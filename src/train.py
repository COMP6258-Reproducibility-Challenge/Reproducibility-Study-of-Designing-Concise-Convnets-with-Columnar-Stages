import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from datasets import build_dataloaders
from models import build_model
from utils import (
    AverageMeter,
    CSVLogger,
    accuracy_top1,
    ensure_dir,
    get_device,
    load_config,
    set_seed,
)


# Train model for one epoch
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for images, targets in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()

        acc = accuracy_top1(outputs, targets)

        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc, images.size(0))

    return loss_meter.avg, acc_meter.avg


# Run validation
@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for images, targets in tqdm(loader, desc="Val", leave=False):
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
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to checkpoint to resume from, e.g. results/checkpoints/convnext_tiny_last.pth",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    set_seed(config.get("seed", 0))

    device = get_device()
    print(f"Using device: {device}")

    model_config = config["model"]
    training_config = config["training"]
    output_config = config["output"]

    model = build_model(
        model_name=model_config["name"],
        num_classes=model_config.get("num_classes", 100),
        pretrained=model_config.get("pretrained", False),
    )
    model = model.to(device)

    train_loader, val_loader = build_dataloaders(config)

    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=training_config.get("lr", 1e-3),
        weight_decay=training_config.get("weight_decay", 0.05),
    )

    epochs = training_config.get("epochs", 100)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    log_path = Path(output_config["log_path"])
    checkpoint_path = Path(output_config["checkpoint_path"])

    # e.g. convnext_tiny_best.pth -> convnext_tiny_last.pth
    last_checkpoint_path = checkpoint_path.with_name(
        checkpoint_path.stem.replace("_best", "_last") + checkpoint_path.suffix
    )

    ensure_dir(log_path.parent)
    ensure_dir(checkpoint_path.parent)

    logger = CSVLogger(
        log_path,
        fieldnames=[
            "epoch",
            "train_loss",
            "val_loss",
            "train_acc",
            "val_acc",
            "lr",
            "time",
        ],
    )

    best_val_acc = 0.0
    start_epoch = 0

    # Resume from checkpoint if provided
    if args.resume is not None:
        resume_path = Path(args.resume)
        print(f"Resuming from checkpoint: {resume_path}")

        checkpoint = torch.load(resume_path, map_location=device)

        model.load_state_dict(checkpoint["model_state_dict"])

        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        else:
            print("Warning: optimizer_state_dict not found in checkpoint.")

        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        else:
            print("Warning: scheduler_state_dict not found in checkpoint.")

        start_epoch = checkpoint.get("epoch", -1) + 1
        best_val_acc = checkpoint.get("best_val_acc", 0.0)

        print(f"Resumed from epoch {start_epoch}, best_val_acc={best_val_acc:.2f}")

    if start_epoch >= epochs:
        print(
            f"start_epoch={start_epoch} is already >= epochs={epochs}. "
            "Nothing to train."
        )
        return

    for epoch in range(start_epoch, epochs):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_loss, val_acc = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        epoch_time = time.time() - start_time

        logger.write(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "lr": lr,
                "time": epoch_time,
            }
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"train_acc={train_acc:.2f} | "
            f"val_acc={val_acc:.2f} | "
            f"lr={lr:.6f} | "
            f"time={epoch_time:.1f}s"
        )

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_acc": best_val_acc,
                    "config": config,
                },
                checkpoint_path,
            )

            print(f"Saved best checkpoint to {checkpoint_path}")

        # Save last checkpoint every epoch
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "config": config,
            },
            last_checkpoint_path,
        )

        print(f"Saved last checkpoint to {last_checkpoint_path}")

        # Save periodic checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            periodic_checkpoint_path = checkpoint_path.with_name(
                checkpoint_path.stem.replace("_best", f"_epoch{epoch + 1:03d}")
                + checkpoint_path.suffix
            )

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_acc": best_val_acc,
                    "config": config,
                },
                periodic_checkpoint_path,
            )

            print(f"Saved periodic checkpoint to {periodic_checkpoint_path}")

    print(f"Best validation accuracy: {best_val_acc:.2f}")


if __name__ == "__main__":
    main()