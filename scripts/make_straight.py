"""A7 straight-line arm (CLAUDE.md §10.3 "R-N + SL-M"): Episodes -> straight-line motions between the same start and
end (eval/baselines.straight_line, full goal: joints linear to the demo's end, gripper switches half way, objects
never carried), same duration, same seed. Export with scripts/export_dp.py --keep-failed (they fail the task).
usage: python scripts/make_straight.py --episodes <dir of .npz> --out <dir> [--count M]
"""
import argparse
from pathlib import Path

from gaussbridge.eval.baselines import straight_line
from gaussbridge.trajectory import Episode, episode_files, episode_to_motion, known_mask, motion_to_episode

p = argparse.ArgumentParser()
p.add_argument("--episodes", required=True, type=Path)
p.add_argument("--out", required=True, type=Path)
p.add_argument("--count", type=int)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
for f in episode_files(a.episodes)[:a.count]:
    ep = Episode.load(f)
    m = episode_to_motion(ep)
    known = known_mask(m["ent_mask"], "full")
    x = straight_line(m["x"] * known[..., None], known, m["ent_mask"])
    sl = motion_to_episode(x, m["log_dur"], ep.obj_names, ep.base_pose,
                           meta={**ep.meta, "source": "straight_line", "cond_file": f.name}, control_freq=ep.control_freq)
    sl.save(a.out / f.name)
print(f"{len(list(a.out.glob('*.npz')))} straight-line episodes -> {a.out}")
