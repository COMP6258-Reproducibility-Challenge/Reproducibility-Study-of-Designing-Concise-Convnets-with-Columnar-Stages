import argparse
import json
import os
import sys

import torch
import torch.nn as nn

# Try to import fvcore for FLOPs; fall back to manual count
try:
    from fvcore.nn import FlopCountAnalysis, parameter_count_table
    HAS_FVCORE = True
except ImportError:
    HAS_FVCORE = False
    print("[INFO] fvcore not found – FLOPs will be approximated via thop if available.")

try:
    from thop import profile as thop_profile
    HAS_THOP = True
except ImportError:
    HAS_THOP = False

# Model loader
def get_model(name: str, num_classes: int = 100) -> nn.Module:
    # Load a model by short name
    name = name.lower().replace("-", "_")
    if name in ("cosnet_a0", "cosnet"):
        # Local model
        sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
        from models.cosnet import CoSNetA0
        return CoSNetA0(num_classes=num_classes)

    if name in ("resnet18", "resnet_18"):
        import torchvision.models as tvm
        m = tvm.resnet18(weights=None, num_classes=num_classes)
        return m

    if name in ("convnext_tiny", "convnext"):
        import torchvision.models as tvm
        m = tvm.convnext_tiny(weights=None, num_classes=num_classes)
        return m

    raise ValueError(f"Unknown model: {name}. Choose from cosnet_a0, resnet18, convnext_tiny")


# Core measurement
def count_parameters(model: nn.Module) -> int:
    # Total trainable parameters
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_flops(model: nn.Module, input_size=(1, 3, 224, 224)) -> float:
    # Returns FLOPs in GigaFLOPs
    # Tries fvcore → thop → warns if neither available
    device = next(model.parameters()).device
    dummy = torch.randn(*input_size).to(device)
    model.eval()

    if HAS_FVCORE:
        flops = FlopCountAnalysis(model, dummy)
        flops.unsupported_ops_warnings(False)
        return flops.total() / 1e9

    if HAS_THOP:
        macs, _ = thop_profile(model, inputs=(dummy,), verbose=False)
        return macs * 2 / 1e9   # MACs → FLOPs

    # Fallback
    print("[WARN] Neither fvcore nor thop found. FLOPs set to -1 (install one for real values).")
    return -1.0


# Report
def measure_model(name: str, num_classes: int = 100) -> dict:
    print(f"\n{'─'*50}")
    print(f"  Model : {name}")
    model = get_model(name, num_classes=num_classes)
    model.eval()

    params = count_parameters(model)
    flops  = count_flops(model)

    result = {
        "model":       name,
        "params":      params,
        "params_M":    round(params / 1e6, 2),
        "flops_G":     round(flops, 3),
    }

    print(f"  Params  : {params:,}  ({result['params_M']} M)")
    if flops >= 0:
        print(f"  FLOPs   : {flops:.3f} G")
    else:
        print("  FLOPs   : N/A (install fvcore or thop)")
    print(f"{'─'*50}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   type=str, default=None,
                        help="Model name: cosnet_a0 | resnet18 | convnext_tiny")
    parser.add_argument("--all",     action="store_true",
                        help="Measure all three models")
    parser.add_argument("--output",  type=str, default=None,
                        help="Optional path to save results JSON")
    parser.add_argument("--num_classes", type=int, default=100)
    args = parser.parse_args()

    models_to_run = (
        ["cosnet_a0", "resnet18", "convnext_tiny"]
        if args.all
        else [args.model]
    )
    if not models_to_run or models_to_run == [None]:
        parser.print_help()
        return

    results = []
    for m in models_to_run:
        results.append(measure_model(m, num_classes=args.num_classes))

    # Comparison table
    print("\n" + "=" * 52)
    print(f"{'Model':<18} {'Params (M)':>12} {'FLOPs (G)':>12}")
    print("-" * 52)
    for r in results:
        flops_str = f"{r['flops_G']:.3f}" if r["flops_G"] >= 0 else "  N/A"
        print(f"{r['model']:<18} {r['params_M']:>12.2f} {flops_str:>12}")
    print("=" * 52)

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved → {args.output}")


if __name__ == "__main__":
    main()