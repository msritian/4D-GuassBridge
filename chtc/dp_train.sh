#!/bin/bash
# A5: ManiSkill Diffusion Policy baseline (R-N) on planner demos, one GPU job per (N, seed).
# usage (chtc/dp_train.sub, image bejuzb0/gaussbridge:0.3): dp_train.sh <num_demos> <seed> <total_iters> [extra train args]
# Optional env: DEMOS=ours (default: our policy_real demos, StackCube-v1_raw_policy_real.tar from release data-a4-v1,
#   seeds 30000-30099, 99 demos) | canon (canonical-knob policy demos, chtc/gen_canon.txt, seeds 30000-30199, shipped as
#   dp_inputs/StackCube-v1_raw_policy_canon.tar) | official (ManiSkill's motion-planning demos, downloaded in the job);
#   CTRL=pd_joint_pos (default) | pd_ee_delta_pos (converted by replay; ManiSkill's own StackCube rgb setting);
#   TASK=StackCube-v1 (default) | PickCube-v1 (canon: <TASK>_raw_policy_canon.tar); SFX: name suffix (e.g. _pick);
#   MAXSTEPS=400 (default): eval episode length (ManiSkill: ~2x the mean demo length);
#   GEN, GEN_M, GEN_GLOB, RENDER, ASSETS, KEEP_FAILED: add exported demos (A6, step 1b below).
# Output: dp_<DEMOS>_<CTRL>_R<N>_s<seed>.tar = runs/<exp> (tensorboard, checkpoints) + GPU memory samples; logs in .out.
set -euo pipefail
n=$1 seed=$2 iters=$3
shift 3
export HOME=$PWD MS_SKIP_ASSET_DOWNLOAD_PROMPT=1 PYTHONUNBUFFERED=1  # caches go under ~; unbuffered: condor_tail shows evals live
demos=${DEMOS:-ours} ctrl=${CTRL:-pd_joint_pos}
task=${TASK:-StackCube-v1}
exp=dp_${demos}${SFX:-}_${ctrl}_R${n}_s${seed}
cpus=${OMP_NUM_THREADS:-$(nproc)}  # HTCondor sets OMP_NUM_THREADS = request_cpus
mkdir -p demos out
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv -l 60 > out/gpu_mem.csv &

# 1. Demos -> demos/real.h5 (state only), then replay to rgb in $ctrl. Replay takes env_kwargs from the demo JSON, and
#    render_backend="sapien_cpu" there makes it use NVIDIA Vulkan where the node mounts it, lavapipe otherwise.
if [ "$demos" = official ]; then
    python -m mani_skill.utils.download_demo "$task" --output_dir dl
    cp "dl/$task/motionplanning/trajectory.h5" demos/real.h5
    python -c "import json; p = 'dl/$task/motionplanning/trajectory.json'; d = json.load(open(p)); \
d['env_info']['env_kwargs']['render_backend'] = 'sapien_cpu'; json.dump(d, open('demos/real.json', 'w'))"
else  # ours / canon: one file in seed order (policy_real 30000-30049 has 49 demos, so N = 50 reaches 30050)
    split=policy_$([ "$demos" = canon ] && echo canon || echo real)
    tar -xf "${task}_raw_$split.tar" -C demos
    python -c "import glob; from mani_skill.trajectory.merge_trajectory import merge_trajectories as m; \
m('demos/real.h5', sorted(glob.glob('demos/${split}_*.h5')))"
fi
if [ "$ctrl" = pd_joint_pos ]; then  # same control mode as recorded: replay states exactly
    replay=(--use-env-states --count "$n")
else  # conversion re-simulates and drops failed demos: replay extra, DP takes the first N
    replay=(--use-first-env-state --count "$((n + 10))")
fi
python -m mani_skill.trajectory.replay_trajectory --traj-path demos/real.h5 -b physx_cpu -o rgb -c "$ctrl" \
    --save-traj "${replay[@]}" -n "$(( n < cpus ? n : cpus ))"
demo_path=demos/real.rgb.$ctrl.physx_cpu.h5 num=$n

# 1b. A6 (R-N + M added demos): GEN = tar of Episode npz files (first GEN_M files matching GEN_GLOB, sorted), exported
#     by scripts/export_dp.py (needs chtc/code.tar) with RENDER=sim (ManiSkill images) | gs (our Gaussians, ASSETS =
#     tar holding scene.splats.pt, background.pt, scene.json); KEEP_FAILED=1 keeps motions that fail re-simulation. Or (gap ablation) EXTRA = tar of raw planner shards,
#     converted by ManiSkill like the real demos, then SWAP = comma list of fields our exporter computes instead
#     (scripts/swap_dp.py: labels+qvel+grasp, any subset; none = ManiSkill's conversion as is). Merged after the first N real
#     demos: DP takes N + M.
if [ -n "${GEN:-}${EXTRA:-}" ]; then
    mkdir -p code gen assets extra && tar -xf code.tar -C code
    export PYTHONPATH=$PWD/code/src
    if [ -n "${GEN:-}" ]; then
        tar -xf "$GEN" -C gen
        [ "${RENDER:-sim}" = gs ] && tar -xf "$ASSETS" -C assets
        python code/scripts/export_dp.py --count "$GEN_M" --render "${RENDER:-sim}" \
            --episodes "$(dirname "$(find gen -name '*.npz' | head -1)")" --glob "${GEN_GLOB:-*.npz}" \
            --assets assets --template "${demo_path%.h5}.json" --out demos/gen.h5 ${KEEP_FAILED:+--keep-failed}
    else
        tar -xf "$EXTRA" -C extra
        python -c "import glob; from mani_skill.trajectory.merge_trajectory import merge_trajectories as m; \
m('extra/raw.h5', sorted(glob.glob('extra/**/*_[0-9]*.h5', recursive=True)))"
        python -m mani_skill.trajectory.replay_trajectory --traj-path extra/raw.h5 -b physx_cpu -o rgb -c "$ctrl" \
            --save-traj --use-first-env-state --count "$((GEN_M + 10))" -n "$cpus"
        python code/scripts/swap_dp.py --src "extra/raw.rgb.$ctrl.physx_cpu.h5" --count "$GEN_M" \
            --swap "${SWAP:-}" --out demos/gen.h5
    fi
    python - "$n" "${demo_path%.h5}" <<'EOF'
import json, os, sys
from mani_skill.trajectory.merge_trajectory import merge_trajectories
n, src = int(sys.argv[1]), sys.argv[2]
d = json.load(open(src + ".json"))
assert len(d["episodes"]) >= n, f"only {len(d['episodes'])} real demos converted"
d["episodes"] = d["episodes"][:n]  # conversion replays N + 10 (failures dropped): keep exactly the first N
json.dump(d, open("demos/real_n.json", "w"))
os.symlink(os.path.abspath(src + ".h5"), "demos/real_n.h5")
merge_trajectories("demos/mix.h5", ["demos/real_n.h5", "demos/gen.h5"])
EOF
    demo_path=demos/mix.h5 num=$((n + GEN_M))
fi

# 2. Run a patched copy of ManiSkill v3.0.1's train_rgbd.py:
#    a. eval envs get render_backend="sapien_cpu" (default "gpu" crashes on nodes without NVIDIA Vulkan, S0.3);
#    b. pd_joint_pos support: v3.0.1 raises NotImplementedError for absolute control modes. Pad after the
#       trajectory with the last action (absolute targets: holds arm and gripper still), as its own NOTE suggests.
#    PATCH=stock applies only (a): ManiSkill's script otherwise as shipped (works for delta control modes only).
python - /opt/ManiSkill/examples/baselines/diffusion_policy/train_rgbd.py <<'EOF'
import os, sys
s = open(sys.argv[1]).read()
patches = [
    ('render_mode="rgb_array",', 'render_mode="rgb_array", render_backend="sapien_cpu",'),
    ('raise NotImplementedError(f"Control Mode {args.control_mode} not supported")', 'self.pad_action_arm = None'),
    ("pad_action = torch.cat((self.pad_action_arm, gripper_action[None]), dim=0)",
     "pad_action = act_seq[-1] if self.pad_action_arm is None else torch.cat((self.pad_action_arm, gripper_action[None]), dim=0)"),
    # c. pd_joint_pos arm actions are radians, but DDPM clips samples to [-1, 1]: the agent maps actions to [-1, 1]
    #    by the per-dimension min/max of the training actions (+5% margin) for the loss and back in get_action, as
    #    the original Diffusion Policy normalizes. Not the action-space (joint-limit) bounds: demos use a narrow slice
    #    of them (joint 1: -0.26..0.05 of ±2.9 rad), so sampling error became degrees (0% success at 20k, 2026-12-03).
    #    `dataset` is the module-level training set, built before the Agent.
    ("""        assert (env.single_action_space.high == 1).all() and (
            env.single_action_space.low == -1
        ).all()
""", """        acts = torch.cat(dataset.trajectories["actions"]).float().cpu()
        lo, hi = acts.min(0).values, acts.max(0).values
        pad = 0.05 * (hi - lo) + 1e-3
        self.register_buffer("act_lo", lo - pad)
        self.register_buffer("act_hi", hi + pad)
        print("action bounds", self.act_lo.tolist(), self.act_hi.tolist())
"""),
    ("    def compute_loss(self, obs_seq, action_seq):\n",
     "    def compute_loss(self, obs_seq, action_seq):\n"
     "        action_seq = 2 * (action_seq - self.act_lo) / (self.act_hi - self.act_lo) - 1\n"),
    ("return noisy_action_seq[:, start:end]  # (B, act_horizon, act_dim)",
     "return (noisy_action_seq[:, start:end] + 1) / 2 * (self.act_hi - self.act_lo) + self.act_lo"),
]
for old, new in patches[:1] if os.environ.get("PATCH") == "stock" else patches:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
open("train_rgbd.py", "w").write(s)
EOF
python train_rgbd.py --env-id "$task" --demo-path "$demo_path" \
    --control-mode "$ctrl" --sim-backend physx_cpu --obs-mode rgb --num-demos "$num" --seed "$seed" \
    --total-iters "$iters" --max-episode-steps "${MAXSTEPS:-400}" --no-capture-video --exp-name "$exp" "$@"

kill %1 || true
mv runs out/
tar -cf "$exp.tar" out
