import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# Plot style setup
COLORS = {
    "CoSNet-A0":      "#E05A2B",
    "ResNet-18":      "#3A86FF",
    "ConvNeXt-Tiny":  "#2ECC71",
}
LINESTYLES = {
    "CoSNet-A0":     "-",
    "ResNet-18":     "--",
    "ConvNeXt-Tiny": "-.",
}

# Global matplotlib style tweaks
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.linestyle":    "--",
    "grid.alpha":        0.4,
    "figure.dpi":        150,
})

# File mapping
MODEL_FILES = {
    "CoSNet-A0":     "cosnet_a0_seed0.csv",
    "ResNet-18":     "resnet18_seed0.csv",
    "ConvNeXt-Tiny": "convnext_tiny_seed0.csv",
}

# Precomputed complexity stats
COMPLEXITY = {
    # model         params(M)   FLOPs(G)
    "CoSNet-A0":     (10.26,     1.497),
    "ResNet-18":     (11.23,     1.819),
    "ConvNeXt-Tiny": (27.90,     4.470),
}

# Placeholder latency values
LATENCY_PLACEHOLDER = {
    "CoSNet-A0":     None,
    "ResNet-18":     None,
    "ConvNeXt-Tiny": None,
}


def load_logs(log_dir: str) -> dict[str, pd.DataFrame]:
    # Load CSV logs
    dfs = {}
    for name, fname in MODEL_FILES.items():
        path = os.path.join(log_dir, fname)
        if os.path.exists(path):
            dfs[name] = pd.read_csv(path)
        else:
            print(f"[WARN] {path} not found – skipping {name}")
    return dfs


def smooth(series: pd.Series, w: int = 3) -> pd.Series:
    return series.rolling(window=w, min_periods=1, center=True).mean()


# Figure 1: Validation Accuracy
def plot_val_acc(dfs: dict, out_dir: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, df in dfs.items():
        ax.plot(df["epoch"], df["val_acc"],
                color=COLORS[name], ls=LINESTYLES[name],
                lw=1.8, label=name, alpha=0.9)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Top-1 Accuracy (%)")
    ax.set_title("Validation Accuracy – ImageNet-100 (100 epochs)")
    ax.legend(framealpha=0.85)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    fig.tight_layout()
    path = os.path.join(out_dir, "fig1_val_acc.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"Saved → {path}")


# Figure 2 : Training vs Validation Loss
def plot_loss_curves(dfs: dict, out_dir: str):
    fig, axes = plt.subplots(1, len(dfs), figsize=(5 * len(dfs), 4.5), sharey=False)
    if len(dfs) == 1:
        axes = [axes]
    for ax, (name, df) in zip(axes, dfs.items()):
        ax.plot(df["epoch"], smooth(df["train_loss"]),
                color=COLORS[name], lw=1.8, label="Train loss")
        ax.plot(df["epoch"], smooth(df["val_loss"]),
                color=COLORS[name], lw=1.8, ls="--", alpha=0.65, label="Val loss")
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend(fontsize=8)
    fig.suptitle("Training vs Validation Loss (smoothed)", y=1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig2_loss_curves.pdf")
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {path}")


# Figure 3 : Overfitting Gap (train_acc - val_acc)
def plot_overfitting_gap(dfs: dict, out_dir: str):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, df in dfs.items():
        gap = df["train_acc"] - df["val_acc"]
        ax.plot(df["epoch"], gap,
                color=COLORS[name], ls=LINESTYLES[name],
                lw=1.8, label=name)
    ax.axhline(0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train Acc − Val Acc  (%)")
    ax.set_title("Generalisation Gap over Training")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "fig3_overfitting_gap.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"Saved → {path}")


# Figure 4 : Final Accuracy vs Params bubble chart
def plot_accuracy_vs_params(dfs: dict, out_dir: str):
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, df in dfs.items():
        best_acc = df["val_acc"].max()
        params, flops = COMPLEXITY[name]
        # scale bubble size by FLOPs
        size = flops * 120
        ax.scatter(params, best_acc, s=size,
                   color=COLORS[name], alpha=0.75, edgecolors="white", lw=1.2)
        ax.annotate(f"{name}\n{best_acc:.1f}%",
                    xy=(params, best_acc),
                    xytext=(8, 4), textcoords="offset points",
                    fontsize=8.5, color=COLORS[name])
    ax.set_xlabel("Parameters (M)  [bubble area ∝ FLOPs]")
    ax.set_ylabel("Best Validation Top-1 Accuracy (%)")
    ax.set_title("Accuracy vs Model Complexity – ImageNet-100")
    fig.tight_layout()
    path = os.path.join(out_dir, "fig4_acc_vs_params.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"Saved → {path}")


# Figure 5 : Summary bar chart
def plot_summary_bar(dfs: dict, out_dir: str):
    names = list(dfs.keys())
    best_accs = [dfs[n]["val_acc"].max() for n in names]
    params    = [COMPLEXITY[n][0] for n in names]
    flops     = [COMPLEXITY[n][1] for n in names]

    x = np.arange(len(names))
    width = 0.25

    fig, ax1 = plt.subplots(figsize=(9, 5))
    # Multiple y-axes for different scales
    ax2 = ax1.twinx()
    ax3 = ax1.twinx()
    ax3.spines["right"].set_position(("axes", 1.14))

    b1 = ax1.bar(x - width,  best_accs, width, label="Top-1 Acc (%)",
                 color=[COLORS[n] for n in names], alpha=0.85)
    b2 = ax2.bar(x,           params,   width, label="Params (M)",
                 color=[COLORS[n] for n in names], alpha=0.50)
    b3 = ax3.bar(x + width,   flops,    width, label="FLOPs (G)",
                 color=[COLORS[n] for n in names], alpha=0.30, hatch="//")

    ax1.set_ylabel("Top-1 Accuracy (%)", color="black")
    ax2.set_ylabel("Parameters (M)")
    ax3.set_ylabel("FLOPs (G)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_title("Model Comparison Summary – ImageNet-100")

    lines = [b1, b2, b3]
    labels = ["Top-1 Acc (%)", "Params (M)", "FLOPs (G)"]
    ax1.legend(lines, labels, loc="lower right", fontsize=8)

    # value labels on accuracy bars
    for rect, v in zip(b1, best_accs):
        ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.2,
                 f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    path = os.path.join(out_dir, "fig5_summary_bar.pdf")
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {path}")


# Figure 6 : Learning-rate schedule
def plot_lr_schedule(dfs: dict, out_dir: str):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for name, df in dfs.items():
        ax.plot(df["epoch"], df["lr"],
                color=COLORS[name], ls=LINESTYLES[name], lw=1.5, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule (Cosine Annealing)")
    ax.legend()
    ax.set_yscale("log")
    fig.tight_layout()
    path = os.path.join(out_dir, "fig6_lr_schedule.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"Saved → {path}")


# Print summary table
def print_summary(dfs: dict):
    print("\n" + "=" * 68)
    print(f"{'Model':<18} {'Best Val Acc':>12} {'Params(M)':>10} {'FLOPs(G)':>9} {'Epoch@Best':>11}")
    print("-" * 68)
    for name, df in dfs.items():
        best_idx = df["val_acc"].idxmax()
        best_acc = df.loc[best_idx, "val_acc"]
        best_ep  = df.loc[best_idx, "epoch"]
        p, f     = COMPLEXITY[name]
        print(f"{name:<18} {best_acc:>11.2f}% {p:>10.1f} {f:>9.2f} {best_ep:>11}")
    print("=" * 68 + "\n")


# Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="results/logs",    help="Directory with CSV logs")
    parser.add_argument("--output", default="results/figures", help="Directory to save figures")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    dfs = load_logs(args.input)
    if not dfs:
        raise FileNotFoundError(f"No CSV logs found in {args.input}")

    print_summary(dfs)
    plot_val_acc(dfs, args.output)
    plot_loss_curves(dfs, args.output)
    plot_overfitting_gap(dfs, args.output)
    plot_accuracy_vs_params(dfs, args.output)
    plot_summary_bar(dfs, args.output)
    plot_lr_schedule(dfs, args.output)
    print(f"\nAll figures saved to: {args.output}")


if __name__ == "__main__":
    main()