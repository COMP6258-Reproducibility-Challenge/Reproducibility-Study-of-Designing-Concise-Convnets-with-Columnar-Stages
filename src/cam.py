import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.models as tvm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

# Basic image setup

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

TRANSFORM = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

COLORS = {
    "CoSNet-A0":     "#E05A2B",
    "ResNet-18":     "#3A86FF",
    "ConvNeXt-Tiny": "#2ECC71",
}


# GradCAM

class GradCAM:
    # Gradient-weighted Class Activation Mapping (Selvaraju et al. 2017)

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.gradients: list = []
        self.activations: list = []

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, output):
        self.activations.append(output.detach())

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients.append(grad_out[0].detach())

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        # Returns normalised CAM in [0,1], shape (H, W)
        self.gradients.clear()
        self.activations.clear()

        self.model.eval()
        x = x.requires_grad_(True)
        logits = self.model(x)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward()

        grads = self.gradients[-1]          # (1, C, H, W)
        acts  = self.activations[-1]        # (1, C, H, W)

        weights = grads.mean(dim=(2, 3), keepdim=True)   # global avg pool
        cam = (weights * acts).sum(dim=1, keepdim=True)   # weighted sum
        cam = F.relu(cam)                                 # keep positive
        cam = cam.squeeze().cpu().numpy()
        # Resize to input size
        cam_t = torch.tensor(cam).unsqueeze(0).unsqueeze(0)
        cam_t = F.interpolate(cam_t, size=(224, 224), mode="bilinear",
                               align_corners=False)
        cam_np = cam_t.squeeze().numpy()
        # Normalise
        if cam_np.max() > cam_np.min():
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        return cam_np


# Model loaders

def load_cosnet(ckpt_path: str, num_classes: int = 100) -> nn.Module:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
    from models.cosnet import CoSNetA0
    model = CoSNetA0(num_classes=num_classes)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def load_resnet18(ckpt_path: str, num_classes: int = 100) -> nn.Module:
    model = tvm.resnet18(weights=None, num_classes=num_classes)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def load_convnext(ckpt_path: str, num_classes: int = 100) -> nn.Module:
    model = tvm.convnext_tiny(weights=None, num_classes=num_classes)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def get_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Return the last convolutional BN layer for GradCAM."""
    if model_name == "cosnet":
        return model.stage5.fuse.bn
    elif model_name == "resnet18":
        return model.layer4[1].bn2
    elif model_name == "convnext":
        # Depthwise 7x7 conv in the last CNBlock — outputs (B, C, H, W)
        return model.features[7][2].block[0]
    raise ValueError(f"Unknown model_name: {model_name}")


# Image helpers

def load_image(path: str | None) -> tuple[torch.Tensor, np.ndarray]:
    # Load image from path, or generate a structured synthetic image
    if path and os.path.exists(path):
        img = Image.open(path).convert("RGB")
        img_np = np.array(img.resize((224, 224)))
    else:
        img_np = _make_synthetic_image()
    tensor = TRANSFORM(Image.fromarray(img_np)).unsqueeze(0)
    return tensor, img_np


def _make_synthetic_image() -> np.ndarray:
    # Create a structured image
    rng = np.random.default_rng(42)
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    # Gradient background
    for i in range(224):
        img[i, :, 0] = int(80 + 80 * i / 224)
        img[:, i, 2] = int(60 + 100 * i / 224)
    # Random circles
    for _ in range(8):
        cx, cy = rng.integers(30, 194, size=2)
        r = rng.integers(15, 45)
        col = rng.integers(100, 255, size=3).tolist()
        ys, xs = np.ogrid[:224, :224]
        mask = (xs - cx)**2 + (ys - cy)**2 <= r**2
        img[mask] = col
    # Add texture
    noise = rng.integers(0, 30, (224, 224, 3), dtype=np.uint8)
    img = np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)
    return img


# Denormalise for display

def denorm(tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img  = tensor.squeeze() * std + mean
    return img.permute(1, 2, 0).clamp(0, 1).numpy()


# Main figure

def make_cam_figure(
    cosnet_cam: np.ndarray,
    resnet_cam: np.ndarray,
    convnext_cam: np.ndarray,
    img_np: np.ndarray,
    out_dir: str,
    title_suffix: str = "",
):

    img_f = img_np.astype(float) / 255.0

    fig = plt.figure(figsize=(16, 8))
    gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.12)

    # Row 0: overlays
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(img_f)
    ax0.set_title("Input Image", fontsize=11, pad=6)
    ax0.axis("off")

    def overlay(ax, img, cam, label, color):
        ax.imshow(img)
        heatmap = plt.cm.jet(cam)[..., :3]
        ax.imshow(heatmap, alpha=0.5)
        ax.set_title(f"{label}\nGradCAM", fontsize=11, pad=6, color=color)
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)
            spine.set_visible(True)

    ax1 = fig.add_subplot(gs[0, 1])
    overlay(ax1, img_f, cosnet_cam, "CoSNet-A0", COLORS["CoSNet-A0"])

    ax2 = fig.add_subplot(gs[0, 2])
    overlay(ax2, img_f, resnet_cam, "ResNet-18", COLORS["ResNet-18"])

    ax3 = fig.add_subplot(gs[0, 3])
    overlay(ax3, img_f, convnext_cam, "ConvNeXt-Tiny", COLORS["ConvNeXt-Tiny"])

    # Row 1: raw CAM maps
    for ax, cam, label, color in [
        (fig.add_subplot(gs[1, 1]), cosnet_cam,   "CoSNet-A0",     COLORS["CoSNet-A0"]),
        (fig.add_subplot(gs[1, 2]), resnet_cam,   "ResNet-18",     COLORS["ResNet-18"]),
        (fig.add_subplot(gs[1, 3]), convnext_cam, "ConvNeXt-Tiny", COLORS["ConvNeXt-Tiny"]),
    ]:
        im = ax.imshow(cam, cmap="jet", vmin=0, vmax=1)
        ax.set_title(f"{label}\n(raw CAM)", fontsize=10, color=color)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Difference map: CoSNet vs ResNet in bottom-left
    ax_diff = fig.add_subplot(gs[1, 0])
    diff = cosnet_cam.astype(float) - resnet_cam.astype(float)
    vmax = max(abs(diff.max()), abs(diff.min()), 0.01)
    im_d = ax_diff.imshow(diff, cmap="bwr", vmin=-vmax, vmax=vmax)
    ax_diff.set_title("Difference\n(CoSNet − ResNet18)", fontsize=10)
    ax_diff.axis("off")
    plt.colorbar(im_d, ax=ax_diff, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"GradCAM Feature Attention Comparison{title_suffix}",
        fontsize=14, fontweight="bold", y=0.98
    )

    path = os.path.join(out_dir, "fig_cam_comparison.pdf")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved → {path}")
    return path


def make_multi_cam_figure(
    cosnet_cams: list[np.ndarray],
    resnet_cams: list[np.ndarray],
    convnext_cams: list[np.ndarray],
    images: list[np.ndarray],
    out_dir: str,
):
    n = min(len(images), 4)
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    if n == 1:
        axes = [axes]

    for i in range(n):
        img_f = images[i].astype(float) / 255.0
        axes[i][0].imshow(img_f)
        axes[i][0].set_title("Input", fontsize=10)
        axes[i][0].axis("off")

        for j, (cam, label, color) in enumerate([
            (cosnet_cams[i],   "CoSNet-A0",     COLORS["CoSNet-A0"]),
            (resnet_cams[i],   "ResNet-18",     COLORS["ResNet-18"]),
            (convnext_cams[i], "ConvNeXt-Tiny", COLORS["ConvNeXt-Tiny"]),
        ]):
            axes[i][j+1].imshow(img_f)
            heatmap = plt.cm.jet(cam)[..., :3]
            axes[i][j+1].imshow(heatmap, alpha=0.5)
            axes[i][j+1].set_title(f"{label}", fontsize=10, color=color)
            axes[i][j+1].axis("off")

    fig.suptitle("GradCAM Attention – CoSNet-A0 vs ResNet-18 vs ConvNeXt-Tiny",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(out_dir, "fig_cam_multi.pdf")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved → {path}")


# CLI

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cosnet",   default="results/checkpoints/cosnet_a0_best.pth")
    parser.add_argument("--resnet",   default="results/checkpoints/resnet18_best.pth")
    parser.add_argument("--convnext", default="results/checkpoints/convnext_tiny_best.pth")
    parser.add_argument("--image",    default=None,
                        help="Optional path to a real input image (JPEG/PNG)")
    parser.add_argument("--output",   default="results/figures")
    parser.add_argument("--num_classes", type=int, default=100)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Load models
    print("Loading CoSNet-A0 …")
    cosnet   = load_cosnet(args.cosnet, num_classes=args.num_classes)

    print("Loading ResNet-18 …")
    resnet   = load_resnet18(args.resnet, num_classes=args.num_classes)

    print("Loading ConvNeXt-Tiny …")
    convnext = load_convnext(args.convnext, num_classes=args.num_classes)

    # Build GradCAM
    cosnet_gradcam   = GradCAM(cosnet,   get_target_layer(cosnet,   "cosnet"))
    resnet_gradcam   = GradCAM(resnet,   get_target_layer(resnet,   "resnet18"))
    convnext_gradcam = GradCAM(convnext, get_target_layer(convnext, "convnext"))

    #  Prepare images
    image_paths = [None, None, None, None]
    if args.image:
        image_paths[0] = args.image

    all_tensors, all_imgs = [], []
    for p in image_paths:
        t, img = load_image(p)
        all_tensors.append(t)
        all_imgs.append(img)

    # Compute CAMs
    cosnet_cams, resnet_cams, convnext_cams = [], [], []
    for i, t in enumerate(all_tensors):
        label = f"Image {i+1}" + (" (real)" if i == 0 and args.image else " (synthetic)")
        print(f"  Computing CAM for {label} …")
        cosnet_cams.append(cosnet_gradcam(t.clone()))
        resnet_cams.append(resnet_gradcam(t.clone()))
        convnext_cams.append(convnext_gradcam(t.clone()))

    # Figures
    make_cam_figure(
        cosnet_cams[0], resnet_cams[0], convnext_cams[0], all_imgs[0],
        out_dir=args.output, title_suffix=" – Image 1"
    )
    make_multi_cam_figure(
        cosnet_cams, resnet_cams, convnext_cams, all_imgs, out_dir=args.output
    )

    # Statistics
    print("\n" + "=" * 68)
    print(f"{'Metric':<30} {'CoSNet-A0':>12} {'ResNet-18':>12} {'ConvNeXt':>12}")
    print("-" * 68)
    for i in range(len(cosnet_cams)):
        cc = cosnet_cams[i]
        rc = resnet_cams[i]
        xc = convnext_cams[i]
        cf = (cc > 0.8).mean()
        rf = (rc > 0.8).mean()
        xf = (xc > 0.8).mean()
        print(f"Image {i+1} – focus ratio (>0.8)  {cf:>12.3f} {rf:>12.3f} {xf:>12.3f}")
    print("=" * 68)
    print(f"\nCAM figures saved to: {args.output}")


if __name__ == "__main__":
    main()