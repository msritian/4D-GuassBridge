#!/bin/bash
# A5: ManiSkill Diffusion Policy baseline (R-N) on our StackCube policy-real demos, one GPU job per (N, seed).
# usage (chtc/dp_train.sub, image bejuzb0/gaussbridge:0.3): dp_train.sh <num_demos> <seed> <total_iters> [extra train args]
# Input: StackCube-v1_raw_policy_real.tar (release data-a4-v1: state-only demos, seeds 30000-30099, 99 demos).
# Output: dp_R<N>_s<seed>.tar = runs/<exp> (tensorboard, checkpoints) + GPU memory samples; logs in the job's .out.
set -euo pipefail
n=$1 seed=$2 iters=$3
shift 3
export HOME=$PWD MS_SKIP_ASSET_DOWNLOAD_PROMPT=1 PYTHONUNBUFFERED=1  # caches go under ~; unbuffered: condor_tail shows evals live
exp=dp_R${n}_s${seed}
cpus=${OMP_NUM_THREADS:-$(nproc)}  # HTCondor sets OMP_NUM_THREADS = request_cpus
mkdir -p demos out
tar -xf StackCube-v1_raw_policy_real.tar -C demos
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv -l 60 > out/gpu_mem.csv &

# 1. One file, seed order (30000-30049 has 49 demos, so N = 50 reaches 30050). The demo JSON's env_kwargs carry
#    render_backend="sapien_cpu", which replay keeps: NVIDIA Vulkan where the node mounts it, lavapipe otherwise.
python -c "from mani_skill.trajectory.merge_trajectory import merge_trajectories as m; \
m('demos/real.h5', ['demos/policy_real_30000.h5', 'demos/policy_real_30050.h5'])"
python -m mani_skill.trajectory.replay_trajectory --traj-path demos/real.h5 --use-env-states -b physx_cpu -o rgb \
    -c pd_joint_pos --save-traj --count "$n" -n "$(( n < cpus ? n : cpus ))"

# 2. Run a patched copy of ManiSkill v3.0.1's train_rgbd.py:
#    a. eval envs get render_backend="sapien_cpu" (default "gpu" crashes on nodes without NVIDIA Vulkan, S0.3);
#    b. pd_joint_pos support: v3.0.1 raises NotImplementedError for absolute control modes. Pad after the
#       trajectory with the last action (absolute targets: holds arm and gripper still), as its own NOTE suggests.
python - /opt/ManiSkill/examples/baselines/diffusion_policy/train_rgbd.py <<'EOF'
import sys
s = open(sys.argv[1]).read()
for old, new in [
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
]:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
open("train_rgbd.py", "w").write(s)
EOF
python train_rgbd.py --env-id StackCube-v1 --demo-path demos/real.rgb.pd_joint_pos.physx_cpu.h5 \
    --control-mode pd_joint_pos --sim-backend physx_cpu --obs-mode rgb --num-demos "$n" --seed "$seed" \
    --total-iters "$iters" --max-episode-steps 400 --no-capture-video --exp-name "$exp" "$@"

kill %1 || true
mv runs out/
tar -cf "$exp.tar" out
