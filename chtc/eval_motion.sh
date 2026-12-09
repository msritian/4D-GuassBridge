#!/bin/bash
# C8: motion-quality evaluation of a trained model on the test split (scripts/eval_motion.py); see chtc/eval_motion.sub.
# usage: eval_motion.sh <run tar from chtc/train.sub> <test episodes tar> <out name> [extra args for eval_motion.py]
set -uo pipefail
run_tar=$1; test_tar=$2; out=$3; shift 3
echo "host $(hostname)  start $(date)  run $run_tar  test $test_tar  args $*"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
mkdir -p code && tar -xzf gb_code.tar.gz -C code
tar -xzf "$run_tar"
tar -xf "$test_tar"
export PYTHONPATH="$PWD/code/src:$PWD/code/scripts" GB_URDF_DIR="$PWD/code/urdf"
python -c "import pytorch_kinematics" 2>/dev/null || pip install --quiet --user pytorch_kinematics==0.7.6
ckpt=$(find . -path ./code -prune -o -name final_ema.pt -print | head -1)
status=0
python code/scripts/eval_motion.py --episodes test --ckpt "$ckpt" --out "$out/$out" "$@" || status=$?
tar -cf "$out.tar" "$out"
echo "end $(date)  exit $status"
exit $status
