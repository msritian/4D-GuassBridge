"""C5: motion-quality evaluation harness (CLAUDE.md §10.1). Scores motion generators on test cases, writes JSON + a
markdown table.

A test case = one start scene (seed) with its R planner reference motions. For each case and goal mode a method
generates S motions from the case's start + goal; they are compared with the references:

    goal "objects"  start + the objects' end (taken from reference 0; for v1 tasks all references share it)
    goal "full"     start + reference 0's complete end (robot included)

Methods available now:
    refs      the references themselves as "samples" (sanity check: coverage = precision = 1, minADE = 0; its APD is
              the diversity of the real data, the target for a good model)
    straight  the straight-line baseline (eval/baselines.py), one deterministic sample
With --ckpt (a C4 final_ema.pt), the trained model (C8, §10.1: S = 32 samples per case and goal):
    model     raw samples, no guidance
    guided    guidance λ (default 1, C6 sweep)
    filtered  guided, then grasp projection + filters (guidance/select.py); scored on the accepted samples only,
              "accept" = their share (cases with none accepted are left out of that method's means)
    forward   forward-only baseline (§8.4): the same model with the end unknown (goal "none"); scored against the
              references as if it had been given the goal
Every method also gets penetration (sphere proxies, guidance/collision.py): mean max excess depth and the share of
samples above 5 mm.

usage:
    python scripts/eval_motion.py --episodes data/episodes/StackCube-v1/dev --out results/c5/StackCube-v1_dev
    python scripts/eval_motion.py --episodes test --out results/c8/PickCube-v1_test --ckpt run/final_ema.pt \
        --methods refs,straight,model,guided,filtered,forward
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from gaussbridge.eval import metrics as M
from gaussbridge.eval.baselines import straight_line
from gaussbridge.model.dataset import MotionDataset
from gaussbridge.sim.kinematics import PandaFK
from gaussbridge.trajectory import Episode, decode_motion, episode_files, known_mask

GOALS = ("objects", "full")


def load_cases(episode_dir):
    """Episodes grouped by start seed -> (dataset over all episodes, {seed: [indices]})."""
    files = episode_files(episode_dir)
    if not files:
        raise SystemExit(f"no .npz episodes in {episode_dir}")
    episodes = [Episode.load(f) for f in files]
    ds = MotionDataset(episodes, endpoint_noise=False)
    cases = defaultdict(list)
    for i, ep in enumerate(episodes):
        cases[ep.meta["seed"]].append(i)
    return ds, dict(sorted(cases.items())), episodes


def condition(ds, idx, goal):
    """Conditioning of a case: the start and goal of its reference 0, as a batch of one."""
    x0 = ds.x0[idx[0]][None]
    ent = ds.ent_mask[None]
    known = known_mask(ent, goal)
    return torch.where(known[..., None], x0, torch.zeros_like(x0)), known, ent


def method_refs(ds, idx, goal):
    return ds.x0[idx], ds.log_dur[idx]


def method_straight(ds, idx, goal):
    x_known, known, ent = condition(ds, idx, goal)
    return straight_line(x_known, known, ent), ds.log_dur[idx[:1]]  # duration: reference 0's (it has none)


METHODS = {"refs": method_refs, "straight": method_straight}
CTX = {}  # set by main when a model is loaded: model, dur_stats, energy, fk, samples, steps, lam, device


def _model_samples(ds, idx, goal, lam):
    """S samples of the model for one case; log-duration re-normalised from the model's stats to the dataset's."""
    from gaussbridge.model.flow import sample
    c = CTX
    S, dev = c["samples"], c["device"]
    x_known, known, ent = condition(ds, idx, goal)
    x_known, known, ent = x_known.expand(S, -1, -1, -1), known.expand(S, -1, -1), ent.expand(S, -1)
    shapes = ds.shapes.expand(S, *ds.shapes.shape)
    g = torch.Generator(dev).manual_seed(int(ds.meta[idx[0]]["seed"]))
    with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
        x, log_dur = sample(c["model"], x_known, known, ent, shapes, steps=c["steps"], generator=g,
                            guidance=c["energy"] if lam else None, guide_scale=lam)
    seconds = log_dur.float() * c["dur_stats"]["sigma"] + c["dur_stats"]["mu"]
    return x.float(), (seconds - ds.dur_stats["mu"]) / ds.dur_stats["sigma"], known


def method_model(ds, idx, goal):
    return _model_samples(ds, idx, goal, 0.0)[:2]


def method_guided(ds, idx, goal):
    return _model_samples(ds, idx, goal, CTX["lam"])[:2]


def method_forward(ds, idx, goal):
    return _model_samples(ds, idx, "none", 0.0)[:2]


def method_filtered(ds, idx, goal):
    from gaussbridge.guidance import select as SEL
    x, log_dur, known = _model_samples(ds, idx, goal, CTX["lam"])
    dur = decode_motion(x, log_dur, ds.dur_stats)["duration"]
    xp, acc, _, _ = SEL.filter_motions(x, known, ds.n_objects, CTX["fk"], CTX["energy"].scene, dur)
    CTX["accept"] = acc.float().mean().item()
    return xp[acc], log_dur[acc]


METHODS |= {"model": method_model, "guided": method_guided, "forward": method_forward, "filtered": method_filtered}


def evaluate(ds, cases, episodes, methods, fk):
    """{method: {goal: {"per_case": [...], "mean": {...}, "std": {...}}}}"""
    results = {}
    for name in methods:
        results[name] = {}
        for goal in GOALS:
            rows = []
            for seed, idx in cases.items():
                CTX.pop("accept", None)
                x, log_dur = METHODS[name](ds, idx, goal)
                if len(x) == 0:
                    continue  # "filtered" accepted nothing for this case
                dur = decode_motion(x, log_dur, ds.dur_stats)["duration"]
                samples = M.motion_tracks(x, ds.n_objects, fk)
                refs = M.motion_tracks(ds.x0[idx], ds.n_objects, fk)
                row = {"seed": seed, "n_refs": len(idx), "n_samples": len(x),
                       **M.case_metrics(samples, refs, dur)}
                end = M.endpoint_errors(x, ds.x0[idx[:1]].expand_as(x), ds.n_objects, fk)
                row |= {"end_obj_pos_cm": end["obj_pos_cm"].mean().item(),
                        "end_obj_rot_deg": end["obj_rot_deg"].mean().item(),
                        "end_tcp_cm": end["tcp_pos_cm"].mean().item(),
                        "coverage_1cm": M.coverage(samples, refs, 0.01).item(),
                        "precision_1cm": M.precision(samples, refs, 0.01).item()}
                if "scene" in CTX:
                    pen = CTX["scene"].max_penetration(x)
                    row |= {"pen_mm": 1000 * pen.mean().item(), "pen_rate": (pen > 0.005).float().mean().item()}
                row["accept"] = CTX.get("accept", 1.0)
                rows.append(row)
            if not rows:
                continue
            keys = [k for k in rows[0] if k not in ("seed", "n_refs", "n_samples")]
            table = torch.tensor([[r[k] for k in keys] for r in rows], dtype=torch.float64)
            results[name][goal] = {
                "per_case": rows,
                "mean": dict(zip(keys, table.mean(0).tolist())),
                "std": dict(zip(keys, (table.std(0) if len(rows) > 1 else torch.zeros(len(keys))).tolist())),
                "n_cases": len(rows),
            }
    return results


COLUMNS = [("end_obj_pos_cm", "end obj (cm)"), ("end_obj_rot_deg", "end rot (deg)"), ("end_tcp_cm", "end TCP (cm)"),
           ("min_ade_m", "minADE (cm)"), ("coverage", "coverage@3cm"), ("precision", "precision@3cm"),
           ("coverage_1cm", "coverage@1cm"), ("precision_1cm", "precision@1cm"),
           ("apd_m", "APD (cm)"), ("jerk", "jerk (m²/s⁶)"), ("pen_mm", "pen (mm)"), ("pen_rate", "pen>5mm"),
           ("accept", "accept")]


def markdown(results, n_cases):
    """One table per goal mode, mean ± std over cases; distances in cm."""
    out = []
    for goal in GOALS:
        out.append(f"\n**Goal: {goal}** ({n_cases} cases, mean ± std over cases)\n")
        out.append("| method | " + " | ".join(c for _, c in COLUMNS) + " |")
        out.append("|---" * (len(COLUMNS) + 1) + "|")
        for name, res in results.items():
            if goal not in res:
                continue
            cells = []
            for key, _ in COLUMNS:
                if key not in res[goal]["mean"]:
                    cells.append("–")
                    continue
                scale = 100 if key.endswith("_m") else 1
                m, s = res[goal]["mean"][key] * scale, res[goal]["std"][key] * scale
                cells.append(f"{m:.3g} ± {s:.2g}" if key == "jerk" else f"{m:.2f} ± {s:.2f}")
            out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--episodes", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="output prefix: writes <out>.json and <out>.md")
    p.add_argument("--methods", default="refs,straight")
    p.add_argument("--ckpt", type=Path, help="C4 final_ema.pt for the model methods")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--max-cases", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    ds, cases, episodes = load_cases(args.episodes)
    cases = dict(list(cases.items())[:args.max_cases])
    dev = args.device
    ds.to(dev)
    fk = PandaFK(episodes[0].meta.get("robot_uid", "panda_wristcam"), device=dev)
    from gaussbridge.guidance.guide import PhysicsEnergy
    energy = PhysicsEnergy(fk, ds.n_objects, device=dev)
    CTX.update(scene=energy.scene, energy=energy, fk=fk, device=dev, samples=args.samples, steps=args.steps,
               lam=args.lam)
    if args.ckpt:
        from gaussbridge.model.dit import MotionDiT
        s = torch.load(args.ckpt, map_location=dev, weights_only=False)
        model = MotionDiT(**s["model_config"]).to(dev)
        model.load_state_dict(s["ema"] if "ema" in s else s["model"])
        CTX.update(model=model.eval().requires_grad_(False), dur_stats=s["dur_stats"])
    results = evaluate(ds, cases, episodes, args.methods.split(","), fk)
    md = markdown(results, len(cases))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(
        {"episodes": str(args.episodes), "cases": {str(k): len(v) for k, v in cases.items()}, "results": results},
        indent=1))
    args.out.with_suffix(".md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
