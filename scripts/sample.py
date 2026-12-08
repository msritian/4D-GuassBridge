"""C6/C9: generate motions with a trained model and write them as Episodes (for A6's exporter / A7's DP runs).

For every conditioning Episode (one per start seed, e.g. the canonical policy demos of release data-a6-v1):
start = its first state, goal = its objects' end pose (object-only goal: the robot end is free) or its full end.
Draw S samples (guided, λ = 1 by default), project grasps, filter (guidance/select.py), pick k by medoid (one
consistent strategy, the default for DP data) or farthest-point order, and write them as
<out>/<seed:05d>_<rank:02d>.npz (rank 0 = first pick), with the start seed in meta so the exporter re-simulates
from env.reset(seed). The start state equals the conditioning episode's exactly (given cells are imposed).

Writes <out>/report.json: per start the filter pass counts, chosen samples, jerk; totals = rejection rates.

usage (CHTC GPU job, chtc/sample.sub):
    python scripts/sample.py --ckpt run/final_ema.pt --episodes canon_new/ --count 100 --out gen --samples 32 --keep 1
"""
import argparse
import json
import time
from pathlib import Path

import torch

from gaussbridge.eval import metrics as M
from gaussbridge.guidance import select as SEL
from gaussbridge.guidance.guide import PhysicsEnergy
from gaussbridge.model.dataset import task_shapes
from gaussbridge.model.dit import MotionDiT
from gaussbridge.model.flow import sample
from gaussbridge.sim.kinematics import PandaFK
from gaussbridge.trajectory import (
    Episode,
    decode_motion,
    episode_files,
    episode_to_motion,
    known_mask,
    motion_to_episode,
)


def load_model(path, device):
    s = torch.load(path, map_location=device, weights_only=False)
    model = MotionDiT(**s["model_config"]).to(device)
    model.load_state_dict(s["ema"] if "ema" in s else s["model"])
    return model.eval().requires_grad_(False), s


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--episodes", required=True, type=Path, help="conditioning Episodes (one per start seed)")
    p.add_argument("--glob", default="*.npz")
    p.add_argument("--count", type=int, default=None, help="number of starts (sorted file order); default all")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--goal", default="objects", choices=["objects", "full"])
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--keep", type=int, default=1)
    p.add_argument("--select", default="medoid", choices=["medoid", "farthest"])
    p.add_argument("--lam", type=float, default=1.0, help="guidance scale (C6 sweep: 1)")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--jerk-max", type=float, default=None, help="jerk filter ceiling (m^2/s^6); default off")
    p.add_argument("--no-filter", action="store_true", help="accept every (projected) sample; filters still reported")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    dev = a.device
    files = [f for f in episode_files(a.episodes) if f.match(a.glob)][:a.count]
    model, ck = load_model(a.ckpt, dev)
    ep0 = Episode.load(files[0])
    k = len(ep0.obj_names)
    if ck.get("obj_names") and list(ck["obj_names"]) != list(ep0.obj_names):
        raise ValueError(f"model objects {ck['obj_names']} != episodes {ep0.obj_names}")
    fk = PandaFK(ep0.meta.get("robot_uid", "panda"), device=dev)
    energy = PhysicsEnergy(fk, k, device=dev)
    shapes = task_shapes(ep0.obj_names).to(dev).expand(a.samples, -1, -1, -1)
    a.out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for f in files:
        ep = Episode.load(f)
        m = episode_to_motion(ep)
        ent = m["ent_mask"].to(dev).expand(a.samples, -1)
        known = known_mask(ent, a.goal)
        x0 = m["x"].to(dev)[None].expand(a.samples, -1, -1, -1)
        x_known = torch.where(known[..., None], x0, torch.zeros_like(x0))
        seed = int(ep.meta["seed"])
        g = torch.Generator(dev).manual_seed(a.seed * 1_000_003 + seed)
        with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            x, log_dur = sample(model, x_known, known, ent, shapes, steps=a.steps, generator=g,
                                guidance=energy if a.lam else None, guide_scale=a.lam)
        x, log_dur = x.float(), log_dur.float()
        dur = decode_motion(x, log_dur, ck["dur_stats"])["duration"]
        xp, acc, tracks, rep = SEL.filter_motions(x, known, k, fk, energy.scene, dur, a.jerk_max)
        chosen = SEL.select(tracks, torch.ones_like(acc) if a.no_filter else acc, a.keep, a.select)
        for rank, i in enumerate(chosen.tolist()):
            meta = {**ep.meta, "source": f"gaussbridge:{a.ckpt.parent.name}/{a.ckpt.name}", "cond_file": f.name,
                    "sample": i, "rank": rank, "goal": a.goal, "lam": a.lam, "select": a.select}
            out = motion_to_episode(xp[i], log_dur[i], ep.obj_names, ep.base_pose, meta=meta,
                                    dur_stats=ck["dur_stats"])
            out.save(a.out / f"{seed:05d}_{rank:02d}.npz")
        ref_tracks = M.motion_tracks(x0[:1], k, fk)
        row = {"seed": seed, "file": f.name, "accepted": int(acc.sum()), "chosen": chosen.tolist(),
               **{f"pass_{n}": int(rep[n].sum()) for n in ("projection", "penetration", "joint_limits", "jerk")},
               "jerk_median": rep["jerk_value"].median().item(),
               "pen_mm_median": 1000 * rep["pen_m"].median().item(),
               "ade_to_cond_cm": 100 * M.ade(tracks[chosen], ref_tracks.expand(len(chosen), -1, -1, -1)).mean().item()
               if len(chosen) else None}
        rows.append(row)
        print(json.dumps(row), flush=True)
    n = len(rows) * a.samples
    totals = {"starts": len(rows), "samples": n, "starts_without_pick": sum(not r["chosen"] for r in rows),
              "accept_rate": sum(r["accepted"] for r in rows) / n, "seconds": round(time.time() - t0, 1),
              **{f"pass_rate_{k_}": sum(r[f"pass_{k_}"] for r in rows) / n
                 for k_ in ("projection", "penetration", "joint_limits", "jerk")}}
    (a.out / "report.json").write_text(json.dumps({"args": {k_: str(v) for k_, v in vars(a).items()},
                                                   "totals": totals, "starts": rows}, indent=1))
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
