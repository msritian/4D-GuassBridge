"""B7 / CLAUDE.md §7.2 use 2 and §10.2: scene-mode reconstruction from the START and END captures of one episode, then
render the whole episode from the policy cameras and compare every frame with ManiSkill (as B5 does for the asset
model).

usage: python scripts/scene_mode.py --episode data/episodes/PickCube-v1/test/20000_00.npz \
           --assets data/assets/PickCube-v1 [--variants asset,robot,full] [--out results/b7] [--set iters=30000 ...]
Variants (the same episode, the same ground truth):
  asset  the B4 asset model (8 random configurations), not retrained: the reference row
  robot  robot links taken from the asset model (a robot is a known, fixed asset), background + objects
         reconstructed from the 2 snapshots (`gs.recon.reconstruct(..., fixed=robot)`)
  full   everything reconstructed from the 2 snapshots
The 2 configurations are captured from every capture camera (rings + policy cameras, CLAUDE.md §7.2) in the state
of the episode's first and last step. Frames are split into "ends" (the 2 captured states) and "between" (every
other step: configurations never seen). `obj_psnr` = PSNR over the pixels ManiSkill labels as a task object.
Writes <out>/<task>_<episode>.json and, with --video, <out>/<task>_<episode>.mp4 (ManiSkill | variants..., one row
per policy camera); --save keeps each variant's model in <out>/<task>_<episode>_<variant>/.
"""
import argparse
import dataclasses
import json
import os
import subprocess
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import gaussbridge.sim.envs as E
from gaussbridge.eval.render_metrics import frame_metrics, lpips_model
from gaussbridge.gs.background import EnvMap
from gaussbridge.gs.recon import ReconConfig, psnr, reconstruct, scene_info
from gaussbridge.gs.render import load_scene, render_episode
from gaussbridge.gs.splats import PartSplats
from gaussbridge.sim.capture import capture_configs, episode_configs, make_policy_env, part_table, sim_render_episode
from gaussbridge.trajectory import Episode


def parse_set(items, cfg):
    for item in items or []:
        k, v = item.split("=", 1)
        cur = getattr(cfg, k)
        val = v.lower() in ("1", "true", "yes") if isinstance(cur, bool) else type(cur)(v)
        cfg = dataclasses.replace(cfg, **{k: val})
    return cfg


def capture_ends(ep, task):
    """Captures dict (B2 format, split train x2) of the episode's first and last state from every capture camera."""
    env = gym.make(E.CAPTURE_ENV[task], obs_mode="rgb+depth+segmentation", sim_backend="physx_cpu",
                   render_backend="sapien_cpu")
    env.reset(seed=ep.meta["seed"])
    if list(ep.obj_names) != list(E.OBJECTS[task]):
        raise ValueError(f"episode objects {ep.obj_names} != {E.OBJECTS[task]}")
    cap = capture_configs(env, episode_configs(ep), ["train", "train"], part_table(env))
    env.close()
    cap["meta"] = {"task": task, "env_id": E.CAPTURE_ENV[task], "robot_uid": ep.meta.get("robot_uid"),
                   "episode": ep.meta, "rings": E.rings_meta(), "mode": "scene (start + end)"}
    return cap


@torch.no_grad()
def masked_psnr(ours, gt, mask):
    """PSNR over the pixels in mask [H,W] (None if empty) for uint8 [H,W,3] images."""
    if not mask.any():
        return None
    a, b = ours.float()[mask] / 255, gt.float()[mask] / 255
    return psnr(a, b)


def score(ours, gt, gt_seg, object_ids, lp, device):
    """Per-camera means over 'all', 'ends' (first/last frame) and 'between' frames + object-pixel PSNR."""
    out = {}
    for uid in gt:
        o, g = ours[uid]["rgb"], gt[uid]
        m = frame_metrics(o, g, lp, device)
        T = len(g)
        ends = np.zeros(T, bool)
        ends[[0, T - 1]] = True
        row = {}
        for name, sel in (("all", np.ones(T, bool)), ("ends", ends), ("between", ~ends)):
            row[name] = {k: float(np.mean(np.asarray(v)[sel])) for k, v in m.items()}
        obj_mask = torch.isin(gt_seg[uid].long(), object_ids)
        op = [masked_psnr(o[t], g[t], obj_mask[t]) for t in range(T)]
        op = [x for x in op if x is not None]
        row["obj_psnr"] = float(np.mean(op)) if op else None
        row["min_psnr"] = float(np.min(m["psnr"]))
        row["psnr_per_frame"] = [round(float(x), 2) for x in m["psnr"]]
        out[uid] = row
    return out


def write_video(path, gt, variants, fps=20, scale=3):
    import imageio
    rows = []
    for uid in gt:
        rows.append(np.concatenate([gt[uid].numpy()] + [v[uid]["rgb"].numpy() for v in variants.values()], 2))
    frames = np.concatenate(rows, 1).repeat(scale, 1).repeat(scale, 2)
    imageio.mimwrite(path, frames, fps=fps, macro_block_size=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--assets", required=True, help="B4 asset model dir (scene.splats.pt, background.pt, scene.json)")
    ap.add_argument("--variants", default="asset,robot,full")
    ap.add_argument("--out", default="results/b7")
    ap.add_argument("--set", nargs="*", help="ReconConfig overrides key=value")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ep = Episode.load(args.episode)
    task = ep.meta["env_id"]
    tag = f"{task}_{Path(args.episode).stem}"
    cfg = parse_set(args.set, ReconConfig())
    assets = next(Path(args.assets).rglob("scene.splats.pt")).parent
    asset = PartSplats.load(assets / "scene.splats.pt", args.device)
    asset_scene = load_scene(assets / "scene.json")
    variants = args.variants.split(",")

    t0 = time.time()
    cap = capture_ends(ep, task)
    capture_s = time.time() - t0
    scene = load_scene(scene_info(cap))
    print(f"captured 2 configurations, {len(cap['cameras'])} cameras, {capture_s:.0f} s", flush=True)

    sim = make_policy_env(task, ep.meta.get("robot_uid"), obs_mode="rgb+segmentation")
    gt, gt_seg = sim_render_episode(sim, ep, segmentation=True)
    names = [p.name for p in part_table(sim)]
    object_ids = torch.tensor([names.index(n) for n in ep.obj_names])
    sim.close()
    lp = lpips_model(args.device)

    report = {"task": task, "episode": Path(args.episode).stem, "seed": ep.meta.get("seed"),
              "frames": len(ep.robot_qpos), "git": git_commit(), "config": dataclasses.asdict(cfg),
              "capture_seconds": round(capture_s, 1), "variants": {}}
    renders = {}
    for name in variants:
        t1 = time.time()
        info = {}
        if name == "asset":
            splats, env_map, sc = asset, EnvMap.load(assets / "background.pt", args.device), asset_scene
        elif name in ("robot", "full"):
            fixed = None
            if name == "robot":
                fixed = asset.subset([n for n, k in zip(asset.part_names, asset.part_kinds) if k == "robot"])
            splats, env_map, info = reconstruct(cap, cfg, args.device, log=lambda m: print(m, flush=True),
                                                fixed=fixed)
            sc = scene
        else:
            raise ValueError(f"unknown variant {name!r}")
        train_s = time.time() - t1
        ours = render_episode(splats, sc, ep, env_map)
        renders[name] = ours
        row = {"num_gaussians": len(splats), "train_seconds": round(train_s, 1),
               "counts": {k: v for k, v in splats.counts().items() if v}, "cameras": score(
                   ours, gt, gt_seg, object_ids, lp, args.device)}
        if "fixed_pruned" in info:
            row["fixed_pruned"] = info["fixed_pruned"]
        report["variants"][name] = row
        print(name, json.dumps({u: {k: c[k] for k in ("all", "ends", "between", "obj_psnr")}
                                for u, c in row["cameras"].items()}), flush=True)
        if args.save and name != "asset":
            d = out / f"{tag}_{name}"
            d.mkdir(exist_ok=True)
            splats.save(d / "scene.splats.pt")
            env_map.save(d / "background.pt")
            (d / "scene.json").write_text(json.dumps(scene_info(cap), indent=1), encoding="utf-8")
    (out / f"{tag}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    if args.video:
        write_video(out / f"{tag}.mp4", gt, renders)
    print(f"wrote {out / (tag + '.json')}")


def git_commit():
    return os.environ.get("GIT_COMMIT") or subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()


if __name__ == "__main__":
    main()
