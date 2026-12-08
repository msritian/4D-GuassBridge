"""B6 acceptance (TASKS.md B6, CLAUDE.md §7.3): check our rendered labels against ManiSkill on one Episode.

  tracks  3D surface points of every moving part (`gs.render.track_points`), posed per step, projected into the
          policy cameras; a point counted visible by our depth test must land on ManiSkill's segmentation of the same
          part (strict pixel, and within 1 px). Acceptance: objects > 98% of visible points.
  flow    our optical flow f (state t -> t+1) must explain ManiSkill's own frames: warping frame t+1 by f onto frame t
          (I_{t+1}(p + f(p)) vs I_t(p)) gives a lower photometric error than zero flow (I_{t+1}(p) vs I_t(p)), on
          pixels where we render a surface; reported on all of them and on the moving ones (|f| > 0.5 px).

usage: python scripts/eval_labels.py --episode data/episodes/PickCube-v1/test/20000_00.npz \
           --world data/assets/PickCube-v1 [--out results/b6]
Writes <out>/<task>_<episode>.json.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from gaussbridge.gs.background import EnvMap
from gaussbridge.gs.render import episode_tracks, load_scene, render_episode, track_points
from gaussbridge.gs.splats import PartSplats
from gaussbridge.sim.capture import make_policy_env, part_table, sim_render_episode
from gaussbridge.trajectory import Episode


def track_check(tr, uid, seg, splats, sim_names):
    """Fraction of visible track points on ManiSkill's segmentation of their own part, per part kind."""
    t_idx = torch.arange(len(seg))[:, None]
    H, W = seg.shape[1:]
    uv, vis = tr[uid]["uv"], tr[uid]["vis"]
    col, row = uv[..., 0].floor().long().clamp(0, W - 1), uv[..., 1].floor().long().clamp(0, H - 1)
    pid = tr["part"]
    sim_id = torch.tensor([sim_names.index(splats.part_names[p]) if splats.part_names[p] in sim_names else -99
                           for p in pid.tolist()])
    hit = seg[t_idx, row, col].long() == sim_id[None]
    near = torch.zeros_like(hit)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            r2, c2 = (row + dr).clamp(0, H - 1), (col + dc).clamp(0, W - 1)
            near |= seg[t_idx, r2, c2].long() == sim_id[None]
    out = {}
    for kind in ("object", "robot"):
        of_kind = torch.tensor([splats.part_kinds[p] == kind for p in pid.tolist()])
        m = of_kind[None] & vis
        n = int(m.sum())
        out[kind] = {"visible_points": n,
                     "visible_frac": round(float(vis[:, of_kind].float().mean()), 3) if of_kind.any() else None,
                     "on_part": round(float(hit[m].float().mean()), 4) if n else None,
                     "on_part_1px": round(float(near[m].float().mean()), 4) if n else None}
    return out


def flow_check(rgb, flow, valid, min_px=0.5):
    """Photometric error (mean abs, 0-255) of warping ManiSkill frame t+1 onto frame t by our flow vs zero flow."""
    I = rgb.float()  # [T,H,W,3]
    T, H, W = I.shape[:3]
    jj, ii = torch.meshgrid(torch.arange(W) + 0.5, torch.arange(H) + 0.5, indexing="xy")
    acc = {k: [0.0, 0.0, 0] for k in ("all", "moving")}
    for t in range(T - 1):
        f = flow[t].float()
        x, y = jj + f[..., 0], ii + f[..., 1]
        grid = torch.stack([x / W * 2 - 1, y / H * 2 - 1], -1)[None]
        warped = F.grid_sample(I[t + 1].permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False)[0]
        warped = warped.permute(1, 2, 0)
        e_flow = (warped - I[t]).abs().mean(-1)
        e_zero = (I[t + 1] - I[t]).abs().mean(-1)
        inside = (x >= 0) & (x < W) & (y >= 0) & (y < H) & valid[t]
        for k, m in (("all", inside), ("moving", inside & (f.norm(dim=-1) > min_px))):
            acc[k][0] += float(e_flow[m].sum())
            acc[k][1] += float(e_zero[m].sum())
            acc[k][2] += int(m.sum())
    return {k: {"pixels": n, "err_flow": round(a / max(n, 1), 3), "err_zero": round(b / max(n, 1), 3)}
            for k, (a, b, n) in acc.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--episode", required=True)
    ap.add_argument("--world", required=True)
    ap.add_argument("--out", default="results/b6")
    ap.add_argument("--points", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    ep = Episode.load(a.episode)
    task = ep.meta["env_id"]
    d = next(Path(a.world).rglob("scene.splats.pt")).parent
    splats = PartSplats.load(d / "scene.splats.pt", a.device)
    env = EnvMap.load(d / "background.pt", a.device)
    scene = load_scene(d / "scene.json")
    r = render_episode(splats, scene, ep, env, depth=True, labels=True, flow=True)
    tr = episode_tracks(splats, scene, ep, track_points(splats, n=a.points), renders=r)

    sim = make_policy_env(task, ep.meta.get("robot_uid"), obs_mode="rgb+segmentation")
    gt, seg = sim_render_episode(sim, ep, segmentation=True)
    sim_names = [p.name for p in part_table(sim)]
    sim.close()

    report = {"task": task, "episode": Path(a.episode).stem, "frames": len(ep.robot_qpos), "world": str(d),
              "cameras": {}}
    for uid in r:
        report["cameras"][uid] = {"tracks": track_check(tr, uid, seg[uid], splats, sim_names),
                                  "flow": flow_check(gt[uid], r[uid]["flow"], r[uid]["valid"])}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{task}_{Path(a.episode).stem}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report["cameras"], indent=1))


if __name__ == "__main__":
    main()
