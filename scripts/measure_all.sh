#!/usr/bin/env bash
# Owner: Member C

python src/complexity.py --model resnet18 --config configs/resnet18.yaml
python src/complexity.py --model cosnet_a0 --config configs/cosnet_a0.yaml
python src/complexity.py --model convnext_tiny --config configs/convnext_tiny.yaml

python src/latency.py --model resnet18 --config configs/resnet18.yaml
python src/latency.py --model cosnet_a0 --config configs/cosnet_a0.yaml
python src/latency.py --model convnext_tiny --config configs/convnext_tiny.yaml
