#!/bin/bash
# The full start + end -> 4D trajectories chain for one test episode (CLAUDE.md §0, §2):
#   1. world   scene mode: rebuild the scene from the episode's START and END captures, robot links from the asset
#              (scripts/scene_mode.py --variants robot --save; also scores it vs ManiSkill = a B7 row), or the asset
#              model (mode=asset)
#   2. motions sample S trajectories between the same start and end with the motion model (scripts/sample.py, C6),
#              keep k by farthest-point selection; object goal, lambda = 0 (C8: guidance raises jerk 4-6x for
#              <= 2 points of penetration); later [sample.py args] override these; skipped when run=none
#   3. 4D      pose the world along every motion and render it (scripts/render_4d.py): policy cameras + novel views,
#              depth, part labels, optical/scene flow, 3D/2D tracks, grid video, path figure
#   4. labels  B6 acceptance of the labels vs ManiSkill on the episode (scripts/eval_labels.py)
# usage (via run.sh): gen4d.sh <task> <episode stem> <asset|scene> <run name|none> <ckpt file name> [sample.py args]
# Inputs (chtc/gen4d.sub): <task>_prune_reset.tar (B4), <task>_episodes_test.tar (release data-a4-v1),
# <run>.tar.gz (a motion-model run from Shivam's chtc/train.sub, or just its <run>/final_ema.pt;
# motion_runs/none.tar.gz = an empty placeholder).
set -euo pipefail
task=$1 ep=$2 mode=$3 run=$4 ckpt=$5
shift 5
mkdir -p assets eps pylib
tar -xf "${task}_prune_reset.tar" -C assets
world=assets/out/$task/prune_reset
[ -f "$world/scene.json" ] || cp "code/artifacts/assets/$task/scene.json" "$world/"
tar -xf "${task}_episodes_test.tar" -C eps
PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q --no-deps --target pylib torchvision==0.20.1 lpips==0.1.4 \
    || echo "pip failed: LPIPS will be skipped"
export PYTHONPATH=$PYTHONPATH:$PWD/pylib
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
cond=$(find eps -name "${ep}.npz" | head -1)
[ -n "$cond" ] || { echo "episode $ep not found"; exit 1; }
echo "== $task $ep mode=$mode run=$run ckpt=$ckpt  $(date)"

if [ "$mode" = scene ]; then
  python code/scripts/scene_mode.py --episode "$cond" --assets "$world" --variants robot --out out/scene --save
  world=out/scene/${task}_${ep}_robot
fi

gen_args=()
if [ "$run" != none ]; then
  [ -f code/scripts/sample.py ] || { echo "code.tar has no scripts/sample.py: archive a commit that includes \
shivam/c4-full-training"; exit 1; }
  mkdir -p run && tar -xzf "${run}.tar.gz" -C run
  ck=$(find run -name "$ckpt" | head -1)
  [ -n "$ck" ] || { echo "no $ckpt in ${run}.tar.gz"; find run -name '*.pt'; exit 1; }
  echo "== sampling with $ck  $(date)"
  python code/scripts/sample.py --ckpt "$ck" --episodes "$(dirname "$cond")" --glob "${ep}.npz" --out out/gen \
      --samples 32 --keep 8 --select farthest --lam 0 "$@"
  gen_args=(--episodes out/gen)
fi

echo "== 4D render  $(date)"
python code/scripts/render_4d.py --world "$world" --ref "$cond" "${gen_args[@]}" --out out/4d --labels --video
echo "== label check  $(date)"
python code/scripts/eval_labels.py --episode "$cond" --world "$world" --out out/labels
echo "== done  $(date)"
