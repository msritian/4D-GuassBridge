#!/bin/bash
# C9: generate motions with a trained model (scripts/sample.py) on one GPU; see chtc/sample.sub.
# usage: sample.sh <run tar from chtc/train.sub> <conditioning episodes tar> <out name> [extra args for sample.py]
# Output: <out name>.tar = <out name>/{<seed>_<rank>.npz, report.json} (the npz tar is A6's GEN input).
set -uo pipefail
run_tar=$1; cond_tar=$2; out=$3; shift 3
echo "host $(hostname)  start $(date)  run $run_tar  cond $cond_tar  args $*"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
mkdir -p code && tar -xzf gb_code.tar.gz -C code
tar -xzf "$run_tar"
mkdir -p cond && tar -xf "$cond_tar" -C cond
export PYTHONPATH="$PWD/code/src" GB_URDF_DIR="$PWD/code/urdf"
python -c "import pytorch_kinematics" 2>/dev/null || pip install --quiet --user pytorch_kinematics==0.7.6
ckpt=$(find . -path ./code -prune -o -name final_ema.pt -print | head -1)
episodes=$(dirname "$(find cond -name '*.npz' | head -1)")
status=0
python code/scripts/sample.py --ckpt "$ckpt" --episodes "$episodes" --out "$out" "$@" || status=$?
tar -cf "$out.tar" "$out"
echo "end $(date)  exit $status"
exit $status
