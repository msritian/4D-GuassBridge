#!/bin/bash
# B4 asset reconstruction on a CHTC GPU node: capture the asset-mode configurations (B2, deterministic from the seed;
# ManiSkill renders with sapien_cpu = NVIDIA Vulkan where the node mounts it, lavapipe otherwise), then reconstruct.
# usage (via run.sh): recon.sh <task> <name> [ReconConfig overrides key=value ...]
# Output: out/<task>/<name>/ = scene.splats.pt, background.pt, <object>.points.npy, recon.json, <task>.recon.{json,png},
# captures.report.json, sheet.png (captures.pt itself is deleted: 200 MB, reproducible).
set -euo pipefail
task=$1 name=$2
shift 2
d=out/$task/$name
mkdir -p "$d"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python code/scripts/capture_assets.py --task "$task" --out "$d/captures.pt" --sheet "$d/sheet.png"
python code/scripts/train_recon.py --captures "$d/captures.pt" --results "$d" --set "$@"
rm "$d/captures.pt"
