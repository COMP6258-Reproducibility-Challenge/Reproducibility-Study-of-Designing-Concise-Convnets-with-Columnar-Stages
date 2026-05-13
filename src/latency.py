import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn


# Model loader
def get_model(name: str, num_classes: int = 100) -> nn.Module:
    name = name.lower().replace("-", "_")
    if name in ("cosnet_a0", "cosnet"):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
        from models.cosnet import CoSNetA0
        return CoSNetA0(num_classes=num_classes)
    if name in ("resnet18", "resnet_18"):
        import torchvision.models as tvm
        return tvm.resnet18(weights=None, num_classes=num_classes)
    if name in ("convnext_tiny", "convnext"):
        import torchvision.models as tvm
        return tvm.convnext_tiny(weights=None, num_classes=num_classes)
    raise ValueError(f"Unknown model: {name}")


# Latency measurement
def measure_latency(
    model: nn.Module,
    input_size: tuple = (1, 3, 224, 224),
    warmup: int = 50,
    runs: int = 200,
    device: str | None = None,
) -> dict:

    # Measure per-image latency and FPS.
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    model.eval()
    dummy = torch.randn(*input_size).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)

    # Sync before timing (GPU)
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    latencies = []
    with torch.no_grad():
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(dummy)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)   # convert to ms

    import statistics
    mean_ms = statistics.mean(latencies)
    std_ms  = statistics.stdev(latencies)
    min_ms  = min(latencies)
    max_ms  = max(latencies)
    fps     = 1000.0 / mean_ms * input_size[0]   # scale by batch size

    return {
        "device":     device,
        "batch_size": input_size[0],
        "warmup":     warmup,
        "runs":       runs,
        "mean_ms":    round(mean_ms, 3),
        "std_ms":     round(std_ms,  3),
        "min_ms":     round(min_ms,  3),
        "max_ms":     round(max_ms,  3),
        "fps":        round(fps,     1),
    }


def benchmark_model(name: str, num_classes: int = 100, batch_size: int = 1) -> dict:
    print(f"\n{'─'*56}")
    print(f"  Benchmarking : {name}  (batch={batch_size})")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device       : {device}")

    model = get_model(name, num_classes=num_classes)
    stats = measure_latency(
        model,
        input_size=(batch_size, 3, 224, 224),
        device=device,
    )

    print(f"  Latency      : {stats['mean_ms']:.2f} ± {stats['std_ms']:.2f} ms")
    print(f"  Throughput   : {stats['fps']:.1f} FPS")
    print(f"{'─'*56}")

    return {"model": name, **stats}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   type=str, default=None,
                        help="cosnet_a0 | resnet18 | convnext_tiny")
    parser.add_argument("--all",     action="store_true",
                        help="Benchmark all three models")
    parser.add_argument("--batch",   type=int, default=1,
                        help="Batch size (default: 1 for latency measurement)")
    parser.add_argument("--output",  type=str, default=None,
                        help="Optional path to save JSON results")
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
        results.append(benchmark_model(m, num_classes=args.num_classes,
                                       batch_size=args.batch))

    # Summary table
    print("\n" + "=" * 60)
    print(f"{'Model':<18} {'Mean (ms)':>10} {'Std (ms)':>9} {'FPS':>8} {'Device':>8}")
    print("-" * 60)
    for r in results:
        print(f"{r['model']:<18} {r['mean_ms']:>10.2f} {r['std_ms']:>9.2f}"
              f" {r['fps']:>8.1f} {r['device']:>8}")
    print("=" * 60)

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved → {args.output}")


if __name__ == "__main__":
    main()