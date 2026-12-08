"""B3 (extended in B4/B5): render a PartSplats scene state from a batch of cameras (CLAUDE.md §7.3)."""
import json
import math
from pathlib import Path

import torch

from gaussbridge import geometry as G
from gaussbridge.gs.raster import rasterize


def render(splats, part_T, viewmats, Ks, width, height, background=None, features=None, env=None,
           backend="auto", near_plane=0.01, far_plane=10.0):
    """Render one scene state (T_world_part [P,4,4]) into C cameras (viewmats [C,4,4], Ks [C,3,3]).

    background: RGB [3] or [C,3] (black if None); env: a `gs.background.EnvMap`, composited per pixel behind the
    splats instead of `background` (rgb + (1 - alpha) * env(ray)); features: extra per-Gaussian channels [N,F]
    (e.g. splats.part_onehot()), composited with a zero background and NOT divided by alpha.
    Returns {"rgb" [C,H,W,3], "features" [C,H,W,F] or None, "depth" [C,H,W,1] (expected z), "alpha" [C,H,W,1],
    "meta"}. RGB is not clamped (clamp to [0,1] only when saving)."""
    if env is not None and background is not None:
        raise ValueError("pass either background or env, not both")
    w = splats.world(part_T)
    viewmats, Ks = viewmats.to(w["means"]), Ks.to(w["means"])
    C = viewmats.shape[0]
    colors = splats.colors(w, G.viewmat_to_campos(viewmats))  # [C,N,3]
    F_ = 0
    if features is not None:
        F_ = features.shape[-1]
        colors = torch.cat([colors, features.to(colors)[None].expand(C, -1, -1)], -1)
    bg = None
    if background is not None or F_:
        rgb_bg = torch.zeros(C, 3, device=colors.device) if background is None else \
            torch.as_tensor(background).to(colors).expand(C, 3)
        bg = torch.cat([rgb_bg, torch.zeros(C, F_, device=colors.device)], -1)
    out, depth, alpha, meta = rasterize(w["means"], w["quats"], w["scales"], w["opacities"], colors, viewmats, Ks,
                                        width, height, backgrounds=bg, near_plane=near_plane, far_plane=far_plane,
                                        backend=backend)
    rgb = out[..., :3]
    if env is not None:
        rgb = rgb + (1 - alpha) * env.render(viewmats, Ks, width, height)
    return {"rgb": rgb, "features": out[..., 3:] if F_ else None, "depth": depth, "alpha": alpha, "meta": meta}


# ---------------------------------------------------------------- B5: trajectories
def load_scene(path):
    """scene.json written next to an asset model by scripts/train_recon.py (`gs.recon.scene_info`):
    {"task", "robot_uid", "static_part_T": {name: [4,4]}, "cameras": {uid: {"K", "width", "height",
    "viewmat" (fixed camera) | "mount": "hand_camera"}}}. Matrices become float32 tensors. `path` may also be the
    `scene_info` dict itself (B7 builds it in memory)."""
    d = json.loads(json.dumps(path) if isinstance(path, dict) else Path(path).read_text(encoding="utf-8"))
    d["static_part_T"] = {k: torch.tensor(v, dtype=torch.float32) for k, v in d["static_part_T"].items()}
    for c in d["cameras"].values():
        c["K"] = torch.tensor(c["K"], dtype=torch.float32)
        if "viewmat" in c:
            c["viewmat"] = torch.tensor(c["viewmat"], dtype=torch.float32)
    return d


def episode_part_T(splats, scene, ep, fk):
    """T_world_part [T,P,4,4] for every state of an Episode (CLAUDE.md §7.1): robot links from FK(robot_qpos) with
    the episode's base pose, objects from obj_pose, background parts from the scene's static poses. Parts without
    Gaussians (e.g. panda_hand_tcp) get the identity."""
    dev = splats.device
    T = len(ep.robot_qpos)
    counts = splats.counts()
    qpos = torch.as_tensor(ep.robot_qpos, dtype=torch.float32)
    links = [n for n, k in zip(splats.part_names, splats.part_kinds) if k == "robot" and n in fk.link_names]
    poses = {k: v.float() for k, v in fk.link_poses(qpos, torch.as_tensor(ep.base_pose), links).items()}
    for k, name in enumerate(ep.obj_names):
        poses[name] = G.pose7_to_matrix(torch.as_tensor(ep.obj_pose[:, k], dtype=torch.float32))
    for name, M in scene["static_part_T"].items():
        poses[name] = M.expand(T, 4, 4)
    out = torch.eye(4).repeat(T, splats.num_parts, 1, 1)
    for i, name in enumerate(splats.part_names):
        if name in poses:
            out[:, i] = poses[name].to(out)
        elif counts[name] > 0:
            raise KeyError(f"no pose for part {name!r} ({counts[name]} Gaussians)")
    return out.to(dev)


def camera_viewmats(scene, ep, fk, cameras=None):
    """{uid: viewmat [T,4,4]} for the scene's policy cameras (or `cameras`): fixed cameras repeated, the hand camera
    from FK of the episode's qpos."""
    T = len(ep.robot_qpos)
    out = {}
    for uid, c in scene["cameras"].items():
        if cameras is not None and uid not in cameras:
            continue
        if "viewmat" in c:
            out[uid] = c["viewmat"].expand(T, 4, 4)
        else:
            qpos = torch.as_tensor(ep.robot_qpos, dtype=torch.float32)
            out[uid] = fk.hand_camera_viewmat(qpos, torch.as_tensor(ep.base_pose)).float()
    return out


def project_clamped(points, viewmat, K, near=0.01):
    """G.project with camera z clamped to >= near (points behind the camera get finite, meaningless pixels; they are
    culled by the rasteriser anyway). -> uv [..., N, 2], z [..., N] (unclamped)."""
    pc = points @ viewmat[..., :3, :3].transpose(-1, -2) + viewmat[..., None, :3, 3]
    z = pc[..., 2]
    uvw = pc @ K.transpose(-1, -2)
    return uvw[..., :2] / z.clamp_min(near)[..., None], z


@torch.no_grad()
def render_episode(splats, scene, ep, env=None, cameras=None, steps=None, depth=False, labels=False, flow=False,
                   fk=None, backend="auto"):
    """Render an Episode (planner demo or generated motion) from the scene's cameras (policy cameras, plus any added
    with `orbit_cameras`). -> {uid: {"rgb": uint8 [T,H,W,3], "depth": float32 [T,H,W] m (if depth),
    "label": int16 [T,H,W] part index, -1 = none (if labels), "flow": float32 [T,H,W,2], "scene_flow": float32
    [T,H,W,3], "valid": bool [T,H,W] (if flow)}} as CPU tensors. `steps` = indices of the states to render (default
    all).

    B6 (CLAUDE.md §7.3) flow, from state t to state t+1 of the episode (zero at the last state):
      scene_flow  world displacement of the surface seen at a pixel, μ_w(t+1) − μ_w(t) per Gaussian, alpha-normalised
      flow        optical flow in pixels (du right, dv down): each Gaussian's projection in camera(t+1) minus its
                  projection in camera(t), alpha-normalised, so a moving hand camera is included. Pixel p of frame t
                  shows what frame t+1 shows at p + flow(p).
    Both are averages over the Gaussians blended at a pixel: exact for rigid parts away from part boundaries; set
    only where alpha > 0.5 (`valid`), 0 elsewhere (sky / far ground come from the EnvMap and have no flow)."""
    from gaussbridge.sim.kinematics import PandaFK  # pytorch_kinematics only; no ManiSkill
    fk = fk or PandaFK(ep.meta.get("robot_uid") or scene["robot_uid"])
    part_T = episode_part_T(splats, scene, ep, fk)
    T = len(part_T)
    vms = camera_viewmats(scene, ep, fk, cameras)
    steps = range(T) if steps is None else list(steps)
    onehot = splats.part_onehot() if labels else None
    means = {}

    def world_means(t):
        if t not in means:
            means[t] = splats.world(part_T[t])["means"]
        return means[t]

    out = {}
    for uid, vm in vms.items():
        c = scene["cameras"][uid]
        K, W, H = c["K"].to(splats.device), c["width"], c["height"]
        vm = vm.to(splats.device)
        rgb, dep, lab, flo, sfl, val = [], [], [], [], [], []
        for t in steps:
            feats = [onehot] if labels else []
            if flow:
                n = min(t + 1, T - 1)
                a, b = world_means(t), world_means(n)
                uv_a, _ = project_clamped(a, vm[t], K)
                uv_b, _ = project_clamped(b, vm[n], K)
                feats += [b - a, uv_b - uv_a]
            f = torch.cat(feats, -1) if feats else None
            o = render(splats, part_T[t], vm[t:t + 1], K[None], W, H, features=f, env=env, backend=backend)
            rgb.append((o["rgb"][0].clamp(0, 1) * 255).round().to(torch.uint8).cpu())
            a = o["alpha"][0, ..., 0]
            if depth:
                dep.append(o["depth"][0, ..., 0].cpu())
            if labels:
                lab.append(torch.where(a > 0.5, o["features"][0, ..., :splats.num_parts].argmax(-1), -1)
                           .to(torch.int16).cpu())
            if flow:
                ok = a > 0.5
                fl = torch.where(ok[..., None], o["features"][0, ..., -5:] / a.clamp_min(1e-6)[..., None], 0.0)
                sfl.append(fl[..., :3].cpu())
                flo.append(fl[..., 3:].cpu())
                val.append(ok.cpu())
        out[uid] = {"rgb": torch.stack(rgb)}
        if depth:
            out[uid]["depth"] = torch.stack(dep)
        if labels:
            out[uid]["label"] = torch.stack(lab)
        if flow:
            out[uid].update(flow=torch.stack(flo), scene_flow=torch.stack(sfl), valid=torch.stack(val))
    return out


def orbit_cameras(n=4, elevation_deg=35.0, radius=1.1, center=(-0.15, 0.0, 0.15), size=256, fovy_deg=60.0,
                  azimuth0_deg=0.0, prefix="orbit"):
    """n novel fixed cameras on a circle around the workspace (the wide capture ring's radius, centre, resolution and
    field of view, CLAUDE.md §7.2), azimuths azimuth0 + k·360/n measured from +x. -> {uid: scene camera dict}; add
    them to `scene["cameras"]` to render an episode from views no policy camera has."""
    K = G.fov_to_K(math.radians(fovy_deg), size, size)
    el = math.radians(elevation_deg)
    cx, cy, cz = center
    out = {}
    for k in range(n):
        az = math.radians(azimuth0_deg + 360.0 * k / n)
        eye = (cx + radius * math.cos(el) * math.cos(az), cy + radius * math.cos(el) * math.sin(az),
               cz + radius * math.sin(el))
        out[f"{prefix}_{k}"] = {"K": K, "width": size, "height": size, "viewmat": G.look_at_viewmat(eye, center)}
    return out


def track_points(splats, parts=None, n=64, seed=0, backend="auto"):
    """3D track query points: {part: canonical-frame SURFACE points [n,3]} (`surface_points`, so they lie where the
    part is seen, not on interior blobs). Default parts = every robot link and object that has Gaussians (the parts
    that move)."""
    counts = splats.counts()
    if parts is None:
        parts = [p for p, k in zip(splats.part_names, splats.part_kinds) if k in ("robot", "object") and counts[p]]
    return {p: surface_points(splats, p, n=n, seed=seed, backend=backend)[:, :3] for p in parts}


@torch.no_grad()
def episode_tracks(splats, scene, ep, points, renders=None, cameras=None, tol=0.01, near=0.01, fk=None):
    """B6 3D + 2D point tracks of an Episode (CLAUDE.md §7.3). points: {part: canonical [Q_p,3]} (`track_points`).
    -> {"part": int64 [Q] part index (splats order), "xyz": float32 [T,Q,3] world positions T_p(t)·x,
        uid: {"uv": [T,Q,2] pixels, "z": [T,Q] camera depth, "vis": bool [T,Q]}} for every camera in `renders`
    (or `cameras`). Visible = in front of the camera, inside the image and, when `renders[uid]["depth"]` (all steps,
    from render_episode(depth=True)) is given, |z − rendered depth at floor(uv)| < tol (1 cm): not occluded."""
    from gaussbridge.sim.kinematics import PandaFK
    fk = fk or PandaFK(ep.meta.get("robot_uid") or scene["robot_uid"])
    part_T = episode_part_T(splats, scene, ep, fk).cpu()  # [T,P,4,4]
    pid = torch.cat([torch.full((len(x),), splats.part_index(p), dtype=torch.long) for p, x in points.items()])
    pts = torch.cat([x.float().cpu() for x in points.values()])  # [Q,3]
    Tq = part_T[:, pid]  # [T,Q,4,4]
    xyz = (Tq[..., :3, :3] @ pts[None, :, :, None]).squeeze(-1) + Tq[..., :3, 3]
    out = {"part": pid, "xyz": xyz}
    uids = list(renders) if renders is not None else (cameras or list(scene["cameras"]))
    vms = camera_viewmats(scene, ep, fk, uids)
    for uid in uids:
        c = scene["cameras"][uid]
        uv, z = project_clamped(xyz, vms[uid].cpu().float(), c["K"].float(), near)
        W, H = c["width"], c["height"]
        vis = (z > near) & (uv[..., 0] >= 0) & (uv[..., 0] < W) & (uv[..., 1] >= 0) & (uv[..., 1] < H)
        d = None if renders is None else renders[uid].get("depth")
        if d is not None:
            if len(d) != len(xyz):
                raise ValueError("occlusion test needs the depth of every step")
            col = uv[..., 0].floor().long().clamp(0, W - 1)
            row = uv[..., 1].floor().long().clamp(0, H - 1)
            Dpix = d[torch.arange(len(d))[:, None], row, col]
            vis &= (Dpix - z).abs() < tol
        out[uid] = {"uv": uv, "z": z, "vis": vis}
    return out


def fibonacci_sphere(n):
    """n roughly uniform unit directions [n, 3]."""
    i = torch.arange(n, dtype=torch.float32) + 0.5
    z = 1 - 2 * i / n
    phi = math.pi * (1 + 5 ** 0.5) * i
    r = torch.sqrt(1 - z ** 2)
    return torch.stack([r * torch.cos(phi), r * torch.sin(phi), z], -1)


@torch.no_grad()
def surface_points(splats, name, n=512, n_views=32, size=128, alpha_min=0.5, seed=0, backend="auto"):
    """Shape-token input [n, 6] = canonical-frame [xyz, rgb] samples of one part's rendered SURFACE (CLAUDE.md §6.4).

    The part is rendered alone (identity pose) from n_views directions around it; pixels with alpha > alpha_min are
    back-projected with the rendered depth, coloured with the rendered base colour, then n are drawn at random.
    Unlike `PartSplats.shape_points` (centres of opaque Gaussians) this does not depend on how optimisation arranged
    the Gaussians: after B4 a cube is a shell of faint surface Gaussians around large opaque interior blobs, so opaque
    centres lie ~1 cm inside a 2 cm half-size cube while the rendered surface is within ~1.5 mm of it."""
    sub = splats.subset([name])
    dev = sub.device
    m = torch.sigmoid(sub.params["opacities"]) > 0.1
    mu = sub.params["means"][m] if m.any() else sub.params["means"]
    c = mu.mean(0)
    r = float((mu - c).norm(dim=-1).max()) + 3 * float(torch.exp(sub.params["scales"]).max())
    K = G.fov_to_K(2 * math.asin(0.25) * 1.2, size, size).to(dev)  # sphere of radius r fills ~80% at distance 4r
    pts, cols = [], []
    for d in fibonacci_sphere(n_views).to(dev):
        up = (0.0, 1.0, 0.0) if abs(float(d[2])) > 0.95 else (0.0, 0.0, 1.0)
        V = G.look_at_viewmat(c + d * 4 * r, c, up)
        o = render(sub, torch.eye(4, device=dev)[None], V[None], K[None], size, size, features=sub.base_rgb(),
                   backend=backend)
        a = o["alpha"][0, ..., 0]
        rows, colsi = (a > alpha_min).nonzero(as_tuple=True)
        pts.append(G.backproject(o["depth"][0, ..., 0], V, K, rows, colsi))
        cols.append((o["features"][0][rows, colsi] / a[rows, colsi, None]).clamp(0, 1))
    pts, cols = torch.cat(pts), torch.cat(cols)
    if len(pts) == 0:
        raise ValueError(f"part {name!r} renders nothing with alpha > {alpha_min}")
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(pts), generator=g)[:n] if len(pts) >= n else torch.randint(len(pts), (n,), generator=g)
    idx = idx.to(dev)
    return torch.cat([pts[idx], cols[idx]], -1)
