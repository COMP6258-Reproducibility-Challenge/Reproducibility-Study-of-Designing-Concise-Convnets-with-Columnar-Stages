import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml


# Read yaml config file
def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Create folder if it does not exist
def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


# Set random seed for reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Use GPU if available, else CPU
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Calculate top-1 accuracy (%)
def accuracy_top1(logits, targets):
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    total = targets.size(0)
    return correct / total * 100.0


# Track running average during training
class AverageMeter:

    def __init__(self):
        self.reset()

    def reset(self):
        self.total = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self):
        if self.count == 0:
            return 0.0
        return self.total / self.count


# Save training logs to CSV
class CSVLogger:

    def __init__(self, path, fieldnames):
        self.path = Path(path)
        self.fieldnames = fieldnames

        ensure_dir(self.path.parent)

        if not self.path.exists():
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def write(self, row):
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)


# Return current time
def current_time():
    return time.time()