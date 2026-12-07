#!/bin/bash
# B5: render 20 planner test episodes with a reconstructed asset and compare with ManiSkill (scripts/eval_render.py).
# usage (via run.sh): eval_render.sh <task> <name>
# Inputs (transferred by chtc/eval_render.sub): <task>_<name>.tar from chtc/recon.sub, <task>_episodes_test.tar
# (release data-a4-v1). Output: out/<task>/<task>.<name>.render.{json,md} + 3 side-by-side videos.
set -euo pipefail
task=$1 name=$2
mkdir -p assets eps pylib
tar -xf "${task}_${name}.tar" -C assets  # -> assets/out/<task>/<name>/ (kept out of ./out, which is returned)
a=assets/out/$task/$name
[ -f "$a/scene.json" ] || cp "code/artifacts/assets/$task/scene.json" "$a/"  # recon jobs before scene.json existed
tar -xf "${task}_episodes_test.tar" -C eps
# LPIPS is not in the image; torchvision must match torch 2.5.1 (--no-deps keeps pip away from torch)
PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q --no-deps --target pylib torchvision==0.20.1 lpips==0.1.4 \
    || echo "pip failed: LPIPS will be skipped"
export PYTHONPATH=$PYTHONPATH:$PWD/pylib
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python code/scripts/eval_render.py --assets "$a" --episodes eps/test --n 20 --videos 3 --out "out/$task" --name "$name"
