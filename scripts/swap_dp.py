"""A6 gap ablation: take a ManiSkill-converted demo file (replay_trajectory -o rgb -c pd_ee_delta_pos), keep its first
--count demos, and replace chosen fields with what our exporter would compute from the same states.
usage: python scripts/swap_dp.py --src real.rgb.pd_ee_delta_pos.physx_cpu.h5 --count 100 --swap labels+qvel --out gen.h5
--swap ('+' list, as HTCondor queue columns split on commas; empty or none = nothing): labels = TCP lead labels
(maniskill_h5.LEAD), qvel = central differences of qpos, grasp = §5 attached rule instead of the simulator's
contact-based is_grasped. Images and other fields are untouched.
"""
import argparse
import json

import h5py
import numpy as np

from gaussbridge.export.maniskill_h5 import EE_DELTA_LIMIT, LEAD, lead_positions
from gaussbridge.sim.envs import OBJECTS
from gaussbridge.sim.extract import attached_mask

p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--count", type=int, required=True)
p.add_argument("--swap", default="")
p.add_argument("--out", required=True)
a = p.parse_args()
swap = {s for s in a.swap.split("+") if s and s != "none"}
assert swap <= {"labels", "qvel", "grasp"}, swap

info = json.load(open(a.src.removesuffix(".h5") + ".json"))
eps = info["episodes"][:a.count]
assert len(eps) == a.count, f"only {len(info['episodes'])} converted demos"
objs = OBJECTS[info["env_info"]["env_id"]]
with h5py.File(a.src) as src, h5py.File(a.out, "w") as out:
    for i, ep in enumerate(eps):
        src.copy(f"traj_{ep['episode_id']}", out, f"traj_{i}")
        g = out[f"traj_{i}"]
        qpos, tcp = g["obs/agent/qpos"][:], g["obs/extra/tcp_pose"][:, :3].astype(np.float64)
        act = g["actions"][:]
        if "labels" in swap:  # world frame = root frame (Panda base has identity rotation, CLAUDE.md §4)
            act[:, :3] = np.clip((lead_positions(tcp, LEAD) - tcp[:-1]) / EE_DELTA_LIMIT, -1, 1)
            g["actions"][...] = act
        if "qvel" in swap:
            g["obs/agent/qvel"][...] = np.gradient(qpos, 1 / 20, axis=0)
        if "grasp" in swap:
            cmd = np.r_[act[:, -1], act[-1, -1]]
            obj = np.stack([g[f"env_states/actors/{n}"][:, :3] for n in objs], 1)
            g["obs/extra/is_grasped"][...] = attached_mask(cmd, qpos[:, 7], obj, tcp).any(1)
        ep["episode_id"] = i
json.dump({**info, "episodes": eps}, open(a.out.removesuffix(".h5") + ".json", "w"), indent=2)
print(f"{len(eps)} demos, swapped {sorted(swap) or 'nothing'} -> {a.out}")
