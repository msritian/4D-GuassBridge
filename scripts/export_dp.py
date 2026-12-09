"""A6: Episode npz files -> a Diffusion Policy demo file (pd_ee_delta_pos, rgb from our Gaussians or from ManiSkill).
usage: python scripts/export_dp.py --episodes <dir of .npz> --count M --render gs|sim [--assets <dir>] \
           --template <real converted demo .json> --out gen.h5 [--glob '*_00.npz']
Each motion is re-simulated under pd_ee_delta_pos from reset(seed) (maniskill_h5.resimulate); motions whose
re-simulation fails the task are dropped and the next file is taken, until M demos are written (--keep-failed keeps
them: the straight-line arm of A7).
--render sim: ManiSkill's own observation images; gs: our Gaussians render the simulated states (scene.splats.pt,
background.pt, scene.json found under --assets, B4/B5). Episodes are taken in sorted file order.
Mix with real demos via mani_skill.trajectory.merge_trajectory (CLAUDE.md §9).
"""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import torch

from gaussbridge.export.maniskill_h5 import resimulate, write_h5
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
p.add_argument("--keep-failed", action="store_true", help="keep motions whose re-simulation fails (straight-line arm)")
a = p.parse_args()

files = sorted(a.episodes.glob(a.glob))
ep0 = Episode.load(files[0])
env = gym.make(ep0.meta["env_id"], obs_mode="rgb", control_mode="pd_ee_delta_pos", sim_backend="physx_cpu",
               render_backend="sapien_cpu", max_episode_steps=100_000)
fk = PandaFK(ep0.meta["robot_uid"])
if a.render == "gs":
    from gaussbridge.gs.background import EnvMap
    from gaussbridge.gs.render import load_scene, render_episode
    from gaussbridge.gs.splats import PartSplats
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    a.assets = next(a.assets.rglob("scene.splats.pt")).parent  # scene.json and background.pt sit next to it
    splats, bg = PartSplats.load(a.assets / "scene.splats.pt", dev), EnvMap.load(a.assets / "background.pt", dev)
    scene = load_scene(a.assets / "scene.json")

items, failed = [], []
for f in files:
    if len(items) == a.count:
        break
    ep = Episode.load(f)
    acts, obs, sim_ep, ok = resimulate(env, ep, fk)
    if not ok:
        failed.append(f.name)
    if not ok and not a.keep_failed:
        print(f"{f.name}: re-simulation failed the task, dropped", flush=True)
        continue
    if a.render == "gs":
        for uid, v in render_episode(splats, scene, sim_ep, bg, fk=fk).items():
            obs["sensor_data"][uid]["rgb"] = v["rgb"].numpy()
    sim_ep.meta["resim_success"] = ok
    items.append((sim_ep, acts, obs))
    print(f"{len(items)}/{a.count} {f.name}: {len(ep.robot_qpos) - 1} -> {len(acts)} steps", flush=True)
assert len(items) == a.count, f"only {len(items)} of {len(files)} motions re-simulate successfully, need {a.count}"
write_h5(a.out, items, a.template)
tried = len(failed) + sum(it[0].meta["resim_success"] for it in items)
print(f"{len(items)} demos -> {a.out}; re-simulation", json.dumps({"tried": tried, "success": 1 - len(failed) / tried}))
