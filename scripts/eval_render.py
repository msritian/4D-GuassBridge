"""B5 acceptance / CLAUDE.md §10.2: render planner test episodes with the Gaussian asset model and compare every frame
with ManiSkill's render of the same state (policy cameras): PSNR, SSIM, LPIPS; side-by-side videos.

usage: python scripts/eval_render.py --assets data/assets/PickCube-v1 --episodes data/episodes/PickCube-v1/test \
           [--n 20] [--out results/b5] [--videos 3] [--name asset]
--assets holds scene.splats.pt, background.pt, scene.json (scripts/train_recon.py). Episodes: ref 0 of the first n
start seeds (`<seed>_00.npz`), so every episode has a different scene. Writes <out>/<task>.<name>.render.{json,md} and
<out>/<task>_<seed>.mp4 (ManiSkill | ours | 4x abs difference, per policy camera stacked vertically).
Needs ManiSkill (ground truth) and a GPU for the Gaussians; LPIPS is skipped (null) if the `lpips` package is missing.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from gaussbridge.gs.background import EnvMap
from gaussbridge.gs.recon import psnr, ssim
from gaussbridge.gs.render import load_scene, render_episode
from gaussbridge.gs.splats import PartSplats
from gaussbridge.sim.capture import make_policy_env, sim_render_episode
from gaussbridge.trajectory import Episode


def lpips_model(device):
    try:
        import lpips
        return lpips.LPIPS(net="alex", verbose=False).to(device).eval()  # downloads AlexNet weights on first use
    except (ImportError, OSError, RuntimeError) as e:  # not installed, or no network for the weights
        print(f"LPIPS skipped: {e!r}", flush=True)
        return None


@torch.no_grad()
def frame_metrics(ours, gt, lp, device, chunk=64):
    """Per-frame PSNR, SSIM, LPIPS (alex, inputs in [-1, 1]) for uint8 [T,H,W,3] pairs."""
    a, b = ours.float().div(255).to(device), gt.float().div(255).to(device)
    out = {"psnr": [psnr(x, y) for x, y in zip(a, b)], "ssim": [float(ssim(x, y)) for x, y in zip(a, b)]}
    if lp is not None:
        vals = []
        for i in range(0, len(a), chunk):
            x, y = (z[i:i + chunk].permute(0, 3, 1, 2) * 2 - 1 for z in (a, b))
            vals += lp(x, y).flatten().tolist()
        out["lpips"] = vals
    return out


def write_video(path, gt, ours, fps=20, scale=3):
    """Rows = cameras; columns = ManiSkill | ours | 4x |difference|; nearest-neighbour upscaled."""
    import imageio
    rows = []
    for uid in gt:
        g, o = gt[uid].numpy(), ours[uid]["rgb"].numpy()
        diff = np.clip(np.abs(g.astype(np.int16) - o.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        rows.append(np.concatenate([g, o, diff], 2))
    frames = np.concatenate(rows, 1).repeat(scale, 1).repeat(scale, 2)
    imageio.mimwrite(path, frames, fps=fps, macro_block_size=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="results/b5")
    ap.add_argument("--videos", type=int, default=3)
    ap.add_argument("--name", default="asset", help="label of this asset model in the output file names")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    assets, out = Path(args.assets), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splats = PartSplats.load(assets / "scene.splats.pt", args.device)
    env_map = EnvMap.load(assets / "background.pt", args.device)
    scene = load_scene(assets / "scene.json")
    task = scene["task"]
    files = sorted(Path(args.episodes).glob("*_00.npz"))[:args.n]
    if len(files) < args.n:
        raise SystemExit(f"only {len(files)} episodes with ref 0 in {args.episodes}")
    sim = make_policy_env(task, scene["robot_uid"])
    lp = lpips_model(args.device)

    per_episode, render_s, n_frames = [], 0.0, 0
    for i, f in enumerate(files):
        ep = Episode.load(f)
        torch.cuda.synchronize() if args.device == "cuda" else None
        t0 = time.time()
        ours = render_episode(splats, scene, ep, env_map)
        torch.cuda.synchronize() if args.device == "cuda" else None
        render_s += time.time() - t0
        n_frames += len(ep.robot_qpos) * len(ours)
        gt = sim_render_episode(sim, ep, cameras=list(ours))
        row = {"episode": f.stem, "seed": ep.meta.get("seed"), "frames": len(ep.robot_qpos), "cameras": {}}
        for uid in ours:
            m = frame_metrics(ours[uid]["rgb"], gt[uid], lp, args.device)
            row["cameras"][uid] = {k: float(np.mean(v)) for k, v in m.items()}
            row["cameras"][uid]["min_psnr"] = float(np.min(m["psnr"]))
        per_episode.append(row)
        print(json.dumps(row), flush=True)
        if i < args.videos:
            write_video(out / f"{task}_{f.stem}.mp4", gt, ours)

    summary = {}
    for uid in per_episode[0]["cameras"]:
        vals = {k: [r["cameras"][uid][k] for r in per_episode] for k in per_episode[0]["cameras"][uid]}
        summary[uid] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in vals.items()
                        if k != "min_psnr"}
        summary[uid]["worst_frame_psnr"] = float(np.min(vals["min_psnr"]))
    git = os.environ.get("GIT_COMMIT") or subprocess.run(  # CHTC jobs run from a git archive: chtc/run.sh sets it
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    report = {"task": task, "name": args.name, "assets": str(assets), "git": git, "num_episodes": len(files),
              "num_frames": n_frames, "ours_ms_per_frame": 1000 * render_s / max(n_frames, 1),
              "summary": summary, "episodes": per_episode}
    (out / f"{task}.{args.name}.render.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    lines = [f"# {task} ({args.name}): Gaussian renders vs ManiSkill, {len(files)} test episodes, {n_frames} frames",
             "", "| camera | PSNR (dB) | SSIM | LPIPS | worst frame PSNR |", "|---|---|---|---|---|"]
    for uid, s in summary.items():
        lp_s = f"{s['lpips']['mean']:.3f} ± {s['lpips']['std']:.3f}" if "lpips" in s else "—"
        lines.append(f"| {uid} | {s['psnr']['mean']:.2f} ± {s['psnr']['std']:.2f} | "
                     f"{s['ssim']['mean']:.3f} ± {s['ssim']['std']:.3f} | {lp_s} | {s['worst_frame_psnr']:.1f} |")
    lines.append(f"\nmean ± std over episodes; ours {report['ours_ms_per_frame']:.1f} ms per camera frame")
    (out / f"{task}.{args.name}.render.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
