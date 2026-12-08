"""The project's output (CLAUDE.md §0, §7.3): 4D trajectories = a Gaussian world posed at every step of each motion
between one start and one end, rendered from any camera with RGB, depth, part labels, optical/scene flow and 3D/2D
point tracks.

    world   a PartSplats model + EnvMap + scene.json: the B4 asset model, or the B7 scene-mode model rebuilt from the
            episode's start + end captures (`scripts/scene_mode.py --variants robot --save` -> <tag>_robot/)
    ref     the conditioning Episode: its first and last states are the start and the end (a planner demo)
    motions generated Episodes between the same start and end (`scripts/sample.py`, C6/C9), or any other Episodes
            (baselines)

usage:
    python scripts/render_4d.py --world data/assets/PickCube-v1 --ref data/episodes/PickCube-v1/test/20000_00.npz \
        --episodes gen/ --out results/4d/PickCube-v1_20000_00 [--orbit 2] [--labels] [--video]

Writes to --out:
    <name>.4d.npz   (--labels) per labelled camera (--label-cameras, default the policy cameras) `<cam>.rgb` u8 [T,H,W,3], `<cam>.depth` f16 m, `<cam>.label` i16 (part
                    index, -1 none), `<cam>.flow` f16 [T,H,W,2] px (t -> t+1), `<cam>.scene_flow` f16 [T,H,W,3] m,
                    `<cam>.valid` bool; tracks `tracks.xyz` f32 [T,Q,3], `tracks.part` [Q], `<cam>.uv` f32 [T,Q,2],
                    `<cam>.vis` bool [T,Q]; `part_names`, `cameras` (json), `meta` (json: the Episode's meta)
    grid.mp4        (--video) rows = ref, motions...; columns = cameras (policy cameras + orbit views)
    paths.png       start frame of the first fixed camera with every motion's TCP (solid) and object (dashed) path
    summary.json    per motion: frames, start/end error vs the ref (object position mm, TCP mm), render ms/frame;
                    diversity (APD of TCP + object tracks on a 64-step grid, cm) among the motions
<name> = ref_<stem> or gen_<stem>.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from gaussbridge.gs.background import EnvMap
from gaussbridge.gs.render import episode_tracks, load_scene, orbit_cameras, render_episode, track_points
from gaussbridge.gs.splats import PartSplats
from gaussbridge.sim.kinematics import PandaFK
from gaussbridge.trajectory import Episode, episode_files


def load_world(path, device):
    d = next(Path(path).rglob("scene.splats.pt")).parent
    splats = PartSplats.load(d / "scene.splats.pt", device)
    env = EnvMap.load(d / "background.pt", device) if (d / "background.pt").exists() else None
    return splats, env, load_scene(d / "scene.json"), d


def path_xyz(ep, fk):
    """TCP and object positions [T, 1+K, 3] of an Episode (metres)."""
    qpos = torch.as_tensor(ep.robot_qpos, dtype=torch.float32)
    tcp = fk.tcp_pose(qpos, torch.as_tensor(ep.base_pose))[..., :3, 3].numpy()
    return np.concatenate([tcp[:, None], ep.obj_pose[..., :3]], 1)


def resample_path(p, n=64):
    t = np.linspace(0, 1, len(p))
    s = np.linspace(0, 1, n)
    return np.stack([np.stack([np.interp(s, t, p[:, k, d]) for d in range(3)], -1) for k in range(p.shape[1])], 1)


def endpoint_errors(ep, ref, fk):
    a, b = path_xyz(ep, fk), path_xyz(ref, fk)
    mm = lambda x, y: float(np.linalg.norm(x - y, axis=-1).max() * 1000)
    return {"start_obj_mm": mm(a[0, 1:], b[0, 1:]), "end_obj_mm": mm(a[-1, 1:], b[-1, 1:]),
            "start_tcp_mm": mm(a[0, 0], b[0, 0]), "end_tcp_mm": mm(a[-1, 0], b[-1, 0])}


def apd_cm(paths):
    """Mean pairwise ADE (cm) of resampled TCP + object paths."""
    if len(paths) < 2:
        return None
    P = np.stack([resample_path(p) for p in paths])
    d = np.linalg.norm(P[:, None] - P[None], axis=-1).mean((-1, -2))
    return float(d[np.triu_indices(len(P), 1)].mean() * 100)


def save_4d(path, r, tracks, splats, cams, meta):
    d = {"part_names": json.dumps(splats.part_names), "cameras": json.dumps(cams), "meta": json.dumps(meta),
         "tracks.xyz": tracks["xyz"].numpy().astype(np.float32), "tracks.part": tracks["part"].numpy()}
    for uid, o in r.items():
        d[f"{uid}.rgb"] = o["rgb"].numpy()
        d[f"{uid}.depth"] = o["depth"].numpy().astype(np.float16)
        d[f"{uid}.label"] = o["label"].numpy()
        d[f"{uid}.flow"] = o["flow"].numpy().astype(np.float16)
        d[f"{uid}.scene_flow"] = o["scene_flow"].numpy().astype(np.float16)
        d[f"{uid}.valid"] = o["valid"].numpy()
        d[f"{uid}.uv"] = tracks[uid]["uv"].numpy().astype(np.float32)
        d[f"{uid}.vis"] = tracks[uid]["vis"].numpy()
    np.savez_compressed(path, **d)


def write_grid(path, rows, height=256, fps=20):
    """rows: [[uint8 [T,H,W,3] per camera] per motion] -> one video; every view scaled (nearest) to `height`,
    shorter motions hold their last frame."""
    import imageio
    T = max(v.shape[0] for row in rows for v in row)

    def fit(v):
        s = max(1, round(height / v.shape[1]))
        v = v.repeat(s, 1).repeat(s, 2)
        return np.concatenate([v, np.repeat(v[-1:], T - len(v), 0)]) if len(v) < T else v

    frames = np.concatenate([np.concatenate([fit(v) for v in row], 2) for row in rows], 1)
    imageio.mimwrite(path, frames, fps=fps, macro_block_size=1)


def draw_paths(path, image, scene_cam, paths, names):
    """Start frame of one fixed camera with each motion's TCP path (solid) and object paths (dashed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from gaussbridge import geometry as G
    H, W = image.shape[:2]
    fig, ax = plt.subplots(figsize=(6, 6 * H / W), dpi=150)
    ax.imshow(image)
    cmap = plt.get_cmap("tab10")
    for i, (p, n) in enumerate(zip(paths, names)):
        uv, _ = G.project(torch.as_tensor(p, dtype=torch.float32), scene_cam["viewmat"], scene_cam["K"])
        col = "white" if n.startswith("ref") else cmap(i % 10)
        lw = 2.5 if n.startswith("ref") else 1.5
        ax.plot(uv[:, 0, 0], uv[:, 0, 1], "-", color=col, lw=lw, label=n)
        for k in range(1, p.shape[1]):
            ax.plot(uv[:, k, 0], uv[:, k, 1], "--", color=col, lw=lw * 0.7)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.legend(fontsize=6, loc="lower right", framealpha=0.6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--world", required=True, help="dir with scene.splats.pt, background.pt, scene.json")
    ap.add_argument("--ref", help="conditioning Episode (start + end); rendered first")
    ap.add_argument("--episodes", nargs="*", default=[], help="generated Episode files or directories")
    ap.add_argument("--max", type=int, default=None, help="at most this many generated motions (sorted)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cameras", default=None, help="comma list of the world's cameras (default: all policy cameras)")
    ap.add_argument("--orbit", type=int, default=2, help="novel views on the capture ring (0 = none)")
    ap.add_argument("--orbit-elevation", type=float, default=35.0)
    ap.add_argument("--orbit-azimuth", type=float, default=60.0, help="azimuth of the first novel view (deg)")
    ap.add_argument("--labels", action="store_true", help="also depth, labels, flow, tracks -> <name>.4d.npz")
    ap.add_argument("--label-cameras", default="policy",
                    help="cameras whose labels are saved: 'policy' (the world's own cameras), 'all', or a comma list")
    ap.add_argument("--track-points", type=int, default=64, help="surface points per moving part")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    splats, env, scene, world_dir = load_world(a.world, a.device)
    cams = a.cameras.split(",") if a.cameras else list(scene["cameras"])
    policy = list(cams)
    if a.orbit:
        extra = orbit_cameras(a.orbit, a.orbit_elevation, azimuth0_deg=a.orbit_azimuth)
        scene["cameras"].update(extra)
        cams += list(extra)
    cam_info = {u: {"K": scene["cameras"][u]["K"].tolist(), "width": scene["cameras"][u]["width"],
                    "height": scene["cameras"][u]["height"],
                    **({"viewmat": scene["cameras"][u]["viewmat"].tolist()} if "viewmat" in scene["cameras"][u]
                       else {"mount": "hand_camera"})} for u in cams}

    items = []
    if a.ref:
        items.append(("ref_" + Path(a.ref).stem, Path(a.ref)))
    gen = []
    for p in map(Path, a.episodes):
        gen += episode_files(p) if p.is_dir() else [p]
    items += [("gen_" + f.stem, f) for f in sorted(gen)[:a.max]]
    if not items:
        raise SystemExit("nothing to render: give --ref and/or --episodes")

    eps = {n: Episode.load(f) for n, f in items}
    ref = eps.get(items[0][0]) if a.ref else None
    robot_uid = next(iter(eps.values())).meta.get("robot_uid") or scene["robot_uid"]
    fk = PandaFK(robot_uid)
    pts = track_points(splats, n=a.track_points) if a.labels else None
    lab_cams = [] if not a.labels else {"all": cams, "policy": policy}.get(a.label_cameras) \
        or a.label_cameras.split(",")
    rgb_cams = [u for u in cams if u not in lab_cams]

    rows, summary, paths = [], {"world": str(world_dir), "cameras": cams, "motions": {}}, []
    for name, ep in eps.items():
        t0 = time.time()
        r = {}
        if lab_cams:
            r.update(render_episode(splats, scene, ep, env, cameras=lab_cams, depth=True, labels=True, flow=True,
                                    fk=fk))
        if rgb_cams:
            r.update(render_episode(splats, scene, ep, env, cameras=rgb_cams, fk=fk))
        if a.device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        T = len(ep.robot_qpos)
        row = {"cond": ep.meta.get("cond_file"), "sample": ep.meta.get("sample"), "frames": T, "seconds": round(T / ep.control_freq, 2),
               "render_ms_per_frame": round(1000 * dt / (T * len(cams)), 2), "source": ep.meta.get("source")}
        if ref is not None:
            row.update(endpoint_errors(ep, ref, fk))
        if a.labels:
            rl = {u: r[u] for u in lab_cams}
            tr = episode_tracks(splats, scene, ep, pts, renders=rl, fk=fk)
            row["track_visible_frac"] = {u: round(float(tr[u]["vis"].float().mean()), 3) for u in lab_cams}
            save_4d(out / f"{name}.4d.npz", rl, tr, splats, {u: cam_info[u] for u in lab_cams}, ep.meta)
        summary["motions"][name] = row
        rows.append([r[u]["rgb"].numpy() for u in cams])
        paths.append(path_xyz(ep, fk))
        print(name, json.dumps(row), flush=True)

    gen_paths = [p for (n, _), p in zip(items, paths) if n.startswith("gen_")]
    summary["generated"] = len(gen_paths)
    summary["apd_cm"] = apd_cm(gen_paths)
    summary["rows"] = [n for n, _ in items]
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    fixed = next((u for u in cams if "viewmat" in scene["cameras"][u]), None)
    if fixed:
        draw_paths(out / "paths.png", rows[0][cams.index(fixed)][0], scene["cameras"][fixed], paths,
                   [n for n, _ in items])
    if a.video:
        write_grid(out / "grid.mp4", rows)
    print(f"wrote {out} ({len(items)} motions, APD {summary['apd_cm']} cm)")


if __name__ == "__main__":
    main()
