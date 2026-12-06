"""A6: Episode npz files -> a Diffusion Policy demo file (pd_ee_delta_pos, rgb from our Gaussians or from ManiSkill).
usage: python scripts/export_dp.py --episodes <dir of .npz> --count M --render gs|sim [--assets <dir>] \
           --template <real converted demo .json> --out gen.h5 [--glob '*_00.npz'] [--check]
--render gs: scene.splats.pt, background.pt, scene.json found under --assets (B4/B5); sim: ManiSkill renders the
same states. --check: also replay each demo closed-loop in ManiSkill (pd_ee_delta_pos, from reset(seed)): task
success and mean TCP gap to the demo.
Episodes are taken in sorted file order. Mix with real demos via mani_skill.trajectory.merge_trajectory (CLAUDE.md §9).
"""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from gaussbridge.export.maniskill_h5 import ee_delta_actions, episode_obs, to_numpy, write_h5
from gaussbridge.sim.capture import make_policy_env, sim_render_episode
from gaussbridge.sim.kinematics import PandaFK
from gaussbridge.trajectory import Episode

p = argparse.ArgumentParser()
p.add_argument("--episodes", required=True, type=Path)
p.add_argument("--glob", default="*.npz")
p.add_argument("--count", type=int, required=True)
p.add_argument("--render", choices=["gs", "sim"], required=True)
p.add_argument("--assets", type=Path)
p.add_argument("--template", required=True)
p.add_argument("--out", required=True)
p.add_argument("--check", action="store_true")
a = p.parse_args()

files = sorted(a.episodes.glob(a.glob))[:a.count]
assert len(files) == a.count, f"{len(files)} episodes match {a.episodes / a.glob}, need {a.count}"
eps = [Episode.load(f) for f in files]
env_id = eps[0].meta["env_id"]
env = make_policy_env(env_id)
fk = PandaFK(eps[0].meta["robot_uid"])
if a.render == "gs":
    from gaussbridge.gs.background import EnvMap
    from gaussbridge.gs.render import load_scene, render_episode
    from gaussbridge.gs.splats import PartSplats
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    a.assets = next(a.assets.rglob("scene.splats.pt")).parent  # scene.json and background.pt sit next to it
    splats, bg = PartSplats.load(a.assets / "scene.splats.pt", dev), EnvMap.load(a.assets / "background.pt", dev)
    scene = load_scene(a.assets / "scene.json")

items = []
for i, ep in enumerate(eps):
    obs0 = to_numpy(env.reset(seed=ep.meta["seed"])[0])
    err = np.abs(obs0["agent"]["qpos"] - ep.robot_qpos[0]).max()
    if err > 1e-3:  # generated motions start from reset(seed) too; anything else means a wrong seed
        raise ValueError(f"{files[i].name}: start qpos differs from reset(seed) by {err:.4f} rad")
    if a.render == "gs":
        rgb = {uid: v["rgb"].numpy() for uid, v in render_episode(splats, scene, ep, bg, fk=fk).items()}
    else:
        rgb = {uid: v.numpy() for uid, v in sim_render_episode(env, ep).items()}
    items.append((ep, ee_delta_actions(ep, fk), episode_obs(ep, fk, obs0, rgb)))
    print(f"{i + 1}/{len(eps)} {files[i].name}: {len(ep.robot_qpos) - 1} steps", flush=True)
write_h5(a.out, items, a.template)
print(f"{len(items)} demos -> {a.out}")

if a.check:  # closed loop, as a policy acts: each step aims at the demo's TCP `lead` steps ahead from where the arm is
    from gaussbridge.export.maniskill_h5 import EE_DELTA_LIMIT, LEAD, lead_positions
    sim = gym.make(env_id, obs_mode="none", control_mode="pd_ee_delta_pos", sim_backend="physx_cpu",
                   render_backend="sapien_cpu", max_episode_steps=100_000)
    ok, gap = [], []
    for ep, act, _ in items:
        p = fk.tcp_pose(ep.robot_qpos, ep.base_pose)[:, :3, 3].double().numpy()
        tgt, L = lead_positions(p, LEAD), len(act)
        sim.reset(seed=ep.meta["seed"])
        for t in range(L + 10):  # + 10 hold steps for the cube to settle (A3)
            now = sim.unwrapped.agent.tcp.pose.p[0].numpy()
            gap += [np.linalg.norm(now - p[t])] if t < L else []
            x = np.r_[np.clip(((tgt[t] if t < L else p[-1]) - now) / EE_DELTA_LIMIT, -1, 1), act[min(t, L - 1), 3]]
            info = sim.step(x.astype(np.float32))[4]
        ok.append(bool(info["success"].item()))
    stats = {"n": len(ok), "success": float(np.mean(ok)), "tcp_gap_mm": 1000 * float(np.mean(gap))}
    print("replay check", json.dumps(stats))
