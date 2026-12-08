#!/bin/bash
# B7: scene-mode reconstruction of one test episode from its start + end captures, rendered over the whole episode and
# compared with ManiSkill (scripts/scene_mode.py; variants asset / robot / full).
# usage (via run.sh): scene_mode.sh <task> <episode stem, e.g. 20000_00> [ReconConfig overrides key=value ...]
# Inputs (chtc/scene_mode.sub): <task>_prune_reset.tar (B4 asset model, chtc/recon.sub), <task>_episodes_test.tar
# (release data-a4-v1). Output: out/<task>_<episode>.{json,mp4}.
set -euo pipefail
task=$1 ep=$2
shift 2
mkdir -p assets eps pylib
tar -xf "${task}_prune_reset.tar" -C assets  # -> assets/out/<task>/prune_reset/
a=assets/out/$task/prune_reset
[ -f "$a/scene.json" ] || cp "code/artifacts/assets/$task/scene.json" "$a/"  # recon jobs before scene.json existed
tar -xf "${task}_episodes_test.tar" -C eps
# LPIPS is not in the image; torchvision must match torch 2.5.1 (--no-deps keeps pip away from torch)
PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q --no-deps --target pylib torchvision==0.20.1 lpips==0.1.4 \
    || echo "pip failed: LPIPS will be skipped"
export PYTHONPATH=$PYTHONPATH:$PWD/pylib
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
f=$(find eps -name "${ep}.npz" | head -1)
set_args=()
if [ $# -gt 0 ]; then set_args=(--set "$@"); fi
python code/scripts/scene_mode.py --episode "$f" --assets "$a" --variants asset,robot,full --out out --video \
    "${set_args[@]}"
