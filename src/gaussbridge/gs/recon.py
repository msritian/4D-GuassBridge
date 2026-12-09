"""B4: articulated multi-configuration reconstruction (CLAUDE.md §7.2).

One canonical Gaussian set per part, optimised across every training configuration: for each sampled view, pose all
parts with that configuration's part_T, render, and compare with the capture (RGB L1 + SSIM, depth, part labels,
foreground mask). Robot links, objects and the near background become Gaussians; the ground beyond `ground_radius`
(it reaches the horizon) and the sky are an `EnvMap` behind them.

Input = the B2 captures dict (`sim/capture.py::load_captures`): cameras[uid] = {rgb [R,H,W,3] u8, depth_mm, seg
[R,H,W] (part index, -1 none), viewmat [R,4,4], K, valid [R]}, part_T [R,P,4,4], part_names/kinds, split [R].
This module imports no ManiSkill code (it runs in a torch + gsplat environment).
"""
import dataclasses
import math
import random
import time

import torch
import torch.nn.functional as F
from torch import nn

from gaussbridge import geometry as G
from gaussbridge.gs.background import EnvMap
from gaussbridge.gs.render import render
from gaussbridge.gs.splats import init_from_points

IGNORE = -1  # = sim.capture.IGNORE: pixel belongs to no part (sky), or to ground modelled by the EnvMap


@dataclasses.dataclass
class ReconConfig:
    iters: int = 30_000
    color_mode: str = "lit"
    sh_degree: int = 1
    # init (CLAUDE.md §7.2)
    max_points: int = 20_000           # per part
    max_pixels_per_view_part: int = 512  # back-projected candidates per (view, part) before the per-part subsample
    init_opacity: float = 0.1
    scale_clamp: tuple = (1e-4, 0.05)
    # ground within this horizontal distance of ground_center (m) is Gaussians; beyond it, the EnvMap
    ground_radius: float = 2.5
    ground_center: tuple = (-0.15, 0.0)
    # view sampling: policy cameras (base/hand) with this probability, capture rings otherwise
    p_policy: float = 0.25
    # loss = (1 - l_ssim) L1 + l_ssim (1 - SSIM) + l_depth |D - D_gt| + l_label CE + l_mask |alpha - fg|
    lambda_ssim: float = 0.2
    lambda_depth: float = 1.0
    lambda_label: float = 0.05
    lambda_mask: float = 0.1
    # learning rates (gsplat simple_trainer defaults at scene_scale 1; means decay to lr_means_final x)
    lr_means: float = 1.6e-4
    lr_means_final: float = 0.01
    lr_scales: float = 5e-3
    lr_quats: float = 1e-3
    lr_opacities: float = 5e-2
    lr_sh0: float = 2.5e-3
    lr_shN: float = 2.5e-3 / 20
    lr_albedo: float = 1e-2            # logit space
    lr_normals: float = 1e-3
    lr_env: float = 1e-2
    lr_lights: float = 0.0             # 0 = keep ManiSkill's exact light values (ambient 0.3, 1/pi)
    # densification (gsplat DefaultStrategy)
    densify: bool = True
    refine_start: int = 500
    refine_stop: int = 15_000
    refine_every: int = 100
    reset_every: int = 3000
    grow_grad2d: float = 2e-4
    # remove Gaussians whose centre leaves their part's observed-surface box grown by this margin (m), every
    # refine_every steps and at the end (stops table floaters); 0 disables
    bounds_margin: float = 0.005
    # 3DGS opacity reset (clamp to opacity_reset_value every reset_every steps while refining; gsplat 1.5.3's own
    # reset never fires, CLAUDE.md §7.2): floaters nothing supports stay transparent and get pruned
    opacity_reset: bool = True
    opacity_reset_value: float = 0.01
    # optional per-(config, part) se(3) correction; configs in pose_fixed stay as captured
    refine_poses: bool = False
    lr_pose: float = 1e-4
    pose_fixed: tuple = (0,)
    backend: str = "auto"
    seed: int = 0
    log_every: int = 500


# ---------------------------------------------------------------- views
@dataclasses.dataclass
class View:
    config: int
    camera: str
    policy: bool
    rgb: torch.Tensor      # [H,W,3] u8
    depth: torch.Tensor    # [H,W] m, 0 = invalid
    label: torch.Tensor    # [H,W] long part index; IGNORE = sky or far ground (EnvMap)
    viewmat: torch.Tensor  # [4,4]
    K: torch.Tensor        # [3,3]

    @property
    def size(self):
        return self.rgb.shape[1], self.rgb.shape[0]  # (W, H)


def ring_names(cap):
    return {ring["name"] for ring in cap.get("meta", {}).get("rings", [])}


def is_policy_camera(cap, uid):
    """Policy cameras are the capture-env cameras that are not part of a capture ring (`<ring>_e.._a..`)."""
    return uid.split("_")[0] not in ring_names(cap)


def scene_info(cap):
    """What the trajectory renderer (B5, `gs.render.load_scene`) needs besides the Gaussians, from B2 captures:
    background part poses (fixed: identical in every configuration) and the policy cameras: a fixed camera keeps its
    viewmat; a robot-mounted one (StackCube's hand_camera) keeps only K and size, its pose comes from FK."""
    names, kinds, part_T = cap["part_names"], cap["part_kinds"], cap["part_T"].float()
    static = {}
    for i, (name, kind) in enumerate(zip(names, kinds)):
        if kind == "background":
            if (part_T[:, i] - part_T[0, i]).abs().max() > 1e-6:
                raise ValueError(f"background part {name!r} moves between configurations")
            static[name] = part_T[0, i].tolist()
    cameras = {}
    for uid, cam in cap["cameras"].items():
        if not is_policy_camera(cap, uid):
            continue
        c = {"K": cam["K"].float().tolist(), "width": int(cam["rgb"].shape[2]), "height": int(cam["rgb"].shape[1])}
        vm = cam["viewmat"].float()
        if (vm - vm[0]).abs().max() < 1e-6:
            c["viewmat"] = vm[0].tolist()
        elif uid == "hand_camera":
            c["mount"] = "hand_camera"  # sim.kinematics.PandaFK.hand_camera_viewmat
        else:
            raise ValueError(f"policy camera {uid!r} moves but is not the hand camera")
        cameras[uid] = c
    meta = cap.get("meta", {})
    return {"task": meta.get("task"), "robot_uid": meta.get("robot_uid"), "static_part_T": static, "cameras": cameras}


def prepare_views(cap, configs, device, ground_radius=2.5, ground_center=(-0.15, 0.0), cameras=None):
    """Valid views of the given configurations on `device`. Ground pixels farther than ground_radius (horizontal,
    from ground_center) are relabelled IGNORE: the EnvMap renders them, so they are background, not Gaussians.
    Defining 'far' in the world (not by camera depth) keeps it consistent across cameras."""
    names = cap["part_names"]
    ground = names.index("ground") if "ground" in names else None
    center = torch.tensor(ground_center, dtype=torch.float32, device=device)
    views = []
    for uid, cam in cap["cameras"].items():
        if cameras is not None and uid not in cameras:
            continue
        K = cam["K"].float().to(device)
        for r in configs:
            if not bool(cam["valid"][r]):
                continue
            depth = cam["depth_mm"][r].to(device).float() / 1000.0
            label = cam["seg"][r].to(device).long()
            viewmat = cam["viewmat"][r].float().to(device)
            if ground is not None:
                rows, cols = (label == ground).nonzero(as_tuple=True)
                if len(rows):
                    xw = G.backproject(depth, viewmat, K, rows, cols)
                    far = ((xw[:, :2] - center).norm(dim=-1) > ground_radius) | (depth[rows, cols] <= 0)
                    label[rows[far], cols[far]] = IGNORE
            views.append(View(r, uid, is_policy_camera(cap, uid), cam["rgb"][r].to(device), depth, label,
                              viewmat, K))
    return views


# ---------------------------------------------------------------- init
def depth_normals(depth, viewmat, K):
    """World-space surface normals [H,W,3] from a z-depth image by central differences, oriented towards the
    camera, and a validity mask [H,W] (all 4 neighbours have depth; the border is invalid)."""
    H, W = depth.shape
    rows, cols = torch.meshgrid(torch.arange(H, device=depth.device), torch.arange(W, device=depth.device),
                                indexing="ij")
    X = G.backproject(depth, viewmat, K, rows.reshape(-1), cols.reshape(-1)).reshape(H, W, 3)
    dx = X[1:-1, 2:] - X[1:-1, :-2]
    dy = X[2:, 1:-1] - X[:-2, 1:-1]
    n = torch.zeros_like(X)
    n[1:-1, 1:-1] = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    ok = torch.zeros(H, W, dtype=torch.bool, device=depth.device)
    d = depth > 0
    ok[1:-1, 1:-1] = d[1:-1, 2:] & d[1:-1, :-2] & d[2:, 1:-1] & d[:-2, 1:-1] & d[1:-1, 1:-1]
    to_cam = G.viewmat_to_campos(viewmat) - X
    n = torch.where(((n * to_cam).sum(-1, keepdim=True) < 0), -n, n)
    ok &= n.norm(dim=-1) > 0.5
    return n, ok


def _cap_per_group(group, cap, generator):
    """Indices keeping at most `cap` random members of every group id (1-D long tensor)."""
    if len(group) == 0:
        return group
    key = group.double() * 2 + torch.rand(len(group), generator=generator, dtype=torch.float64).to(group.device)
    order = key.argsort()
    g = group[order]
    _, counts = torch.unique_consecutive(g, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.arange(len(g), device=g.device) - torch.repeat_interleave(starts, counts)
    return order[rank < cap]


def gather_points(views, part_T, max_pixels_per_view_part=512, max_points=20_000, seed=0):
    """Back-project labelled pixels of every view into their part's canonical frame.
    Returns canonical points [M,3], colours [M,3], canonical normals [M,3], part rotation at capture [M,3,3],
    part ids [M]. Pixels without a valid depth normal get the direction to the camera as normal."""
    gen = torch.Generator().manual_seed(seed)
    pts, cols, nrm, Rs, pids = [], [], [], [], []
    for v in views:
        ok = (v.label != IGNORE) & (v.depth > 0)
        rows, colsi = ok.nonzero(as_tuple=True)
        pid = v.label[rows, colsi]
        keep = _cap_per_group(pid, max_pixels_per_view_part, gen)
        rows, colsi, pid = rows[keep], colsi[keep], pid[keep]
        xw = G.backproject(v.depth, v.viewmat, v.K, rows, colsi)
        n_img, n_ok = depth_normals(v.depth, v.viewmat, v.K)
        nw = n_img[rows, colsi]
        to_cam = F.normalize(G.viewmat_to_campos(v.viewmat) - xw, dim=-1)
        nw = torch.where(n_ok[rows, colsi][:, None], nw, to_cam)
        T = part_T[v.config][pid]  # [m,4,4]
        R, t = T[:, :3, :3], T[:, :3, 3]
        pts.append(torch.einsum("mji,mj->mi", R, xw - t))  # R^T (x - t)
        nrm.append(torch.einsum("mji,mj->mi", R, nw))
        cols.append(v.rgb[rows, colsi].float() / 255.0)
        Rs.append(R)
        pids.append(pid)
    pts, cols, nrm, Rs, pids = (torch.cat(x) for x in (pts, cols, nrm, Rs, pids))
    keep = _cap_per_group(pids, max_points, gen)
    return pts[keep], cols[keep], nrm[keep], Rs[keep], pids[keep]


def part_bounds(points, part_ids, num_parts, margin):
    """Per-part axis-aligned box (canonical frame) of the observed surface points, grown by `margin` m:
    lo, hi [P,3]. Parts without points get an unbounded box."""
    lo = torch.full((num_parts, 3), -math.inf, device=points.device)
    hi = torch.full((num_parts, 3), math.inf, device=points.device)
    for p in part_ids.unique().tolist():
        q = points[part_ids == p]
        lo[p], hi[p] = q.min(0).values - margin, q.max(0).values + margin
    return lo, hi


def outside_bounds(params, lo, hi):
    """[N] bool: Gaussians whose centre lies outside their own part's box (`part_bounds`)."""
    pid = params["part_id"].long()
    mu = params["means"]
    return ((mu < lo[pid]) | (mu > hi[pid])).any(-1)


@torch.no_grad()
def remove(params, optimizers, state, mask):
    """Delete the Gaussians in `mask` [N] from every parameter, its Adam state and the densification state (same
    as gsplat.strategy.ops.remove, without importing gsplat, so it also runs in CPU-only test environments)."""
    keep = ~mask
    for name in list(params.keys()):
        old = params[name]
        new = nn.Parameter(old[keep], requires_grad=old.requires_grad)
        params[name] = new
        opt = optimizers.get(name)
        if opt is None:
            continue
        st = opt.state.pop(old, {})
        for k, v in list(st.items()):
            if k != "step" and torch.is_tensor(v) and v.shape[:1] == mask.shape:
                st[k] = v[keep]
        opt.param_groups[0]["params"] = [new]
        opt.state[new] = st
    for k, v in state.items():
        if torch.is_tensor(v) and v.shape[:1] == mask.shape:
            state[k] = v[keep]


@torch.no_grad()
def reset_opacities(params, optimizers, value, mask=None):
    """Clamp opacities to at most `value` and clear their Adam moments (3DGS opacity reset); only the Gaussians in
    `mask` [N] bool if given (frozen parts keep theirs)."""
    old = params["opacities"]
    clamped = old.clamp_max(math.log(value / (1 - value)))
    new = nn.Parameter(clamped if mask is None else torch.where(mask, clamped, old), requires_grad=True)
    params["opacities"] = new
    opt = optimizers["opacities"]
    st = opt.state.pop(old, {})
    for k, v in list(st.items()):
        if k != "step" and torch.is_tensor(v):
            st[k] = torch.zeros_like(v) if mask is None else torch.where(mask, torch.zeros_like(v), v)
    opt.param_groups[0]["params"] = [new]
    opt.state[new] = st


def init_splats(views, cap, cfg, device, fixed=None):
    """Initial PartSplats and the per-part bounds (`part_bounds` with cfg.bounds_margin, or None if disabled).
    The bounds come from the same back-projected depth points: every part's real surface lies inside them, so a
    Gaussian that leaves them (e.g. a table Gaussian floating 5 cm above the table top) is an artefact.
    fixed: PartSplats whose parts are taken as given (e.g. the robot links of an asset model, B7): those parts get
    no points from the captures and are merged in unchanged (unbounded box)."""
    part_T = cap["part_T"].float().to(device)
    pts, cols, nrm, Rs, pids = gather_points(views, part_T, cfg.max_pixels_per_view_part, cfg.max_points, cfg.seed)
    if fixed is not None:
        keep = ~torch.isin(pids, fixed_part_ids(cap, fixed).to(pids.device))
        pts, cols, nrm, Rs, pids = pts[keep], cols[keep], nrm[keep], Rs[keep], pids[keep]
    meta = {"task": cap.get("meta", {}).get("task"), "source": "B4 recon" if fixed is None else "B7 scene mode"}
    splats = init_from_points(pts, cols, pids, cap["part_names"], cap["part_kinds"], sh_degree=cfg.sh_degree,
                              color_mode=cfg.color_mode, normals=nrm if cfg.color_mode == "lit" else None,
                              point_R=Rs, init_opacity=cfg.init_opacity, scale_clamp=cfg.scale_clamp, meta=meta)
    if fixed is not None:
        splats = type(splats).merge(splats, fixed.to(device))  # part order = cap["part_names"] (splats come first)
        splats.meta.update(meta)
    bounds = part_bounds(pts, pids, len(cap["part_names"]), cfg.bounds_margin) if cfg.bounds_margin > 0 else None
    return splats, bounds


def fixed_part_ids(cap, fixed):
    """Indices (in cap["part_names"]) of the parts of `fixed` that have Gaussians."""
    names = [n for n, c in fixed.counts().items() if c > 0]
    missing = [n for n in names if n not in cap["part_names"]]
    if missing:
        raise KeyError(f"fixed parts not in the captures: {missing}")
    return torch.tensor([cap["part_names"].index(n) for n in names], dtype=torch.long)


@torch.no_grad()
def freeze_grads(params, meta, frozen):
    """Zero the gradients of the frozen Gaussians [N] bool: Adam (zero moments) leaves them unchanged and the
    densification strategy, which reads meta["means2d"].grad, never splits, clones or grows them."""
    for v in params.values():
        if v.grad is not None:
            v.grad[frozen] = 0
    m2d = meta.get("means2d") if meta is not None else None
    if torch.is_tensor(m2d) and m2d.grad is not None:
        m2d.grad[..., frozen, :] = 0


def background_colour(views):
    """Mean colour of IGNORE pixels (far ground + sky): the EnvMap's initial colour."""
    acc, n = torch.zeros(3), 0
    for v in views:
        m = v.label == IGNORE
        if m.any():
            acc += v.rgb[m].float().sum(0).cpu() / 255.0
            n += int(m.sum())
    return (acc / max(n, 1)).tolist()


# ---------------------------------------------------------------- losses and metrics
def _gauss_window(size=11, sigma=1.5, device=None):
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None]).expand(3, 1, size, size).contiguous()


def ssim(a, b, size=11):
    """Mean SSIM of images [H,W,3] in [0,1] (Gaussian window 11, sigma 1.5, as 3DGS)."""
    x, y = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    w = _gauss_window(size, device=a.device).to(a.dtype)
    pad = size // 2
    mu_x, mu_y = F.conv2d(x, w, padding=pad, groups=3), F.conv2d(y, w, padding=pad, groups=3)
    sxx = F.conv2d(x * x, w, padding=pad, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, w, padding=pad, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, w, padding=pad, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return s.mean()


def psnr(a, b):
    return float(-10 * torch.log10(((a - b) ** 2).mean().clamp_min(1e-12)))


def recon_losses(out, view, cfg):
    """Loss terms for one rendered view (render() output with part one-hot features and the EnvMap)."""
    rgb = out["rgb"][0]
    gt = view.rgb.float() / 255.0
    alpha = out["alpha"][0, ..., 0]
    fg = view.label != IGNORE
    terms = {"l1": (rgb - gt).abs().mean(), "ssim": 1 - ssim(rgb, gt)}
    dmask = fg & (view.depth > 0)
    terms["depth"] = (out["depth"][0, ..., 0] - view.depth)[dmask].abs().mean() if dmask.any() else rgb.new_zeros(())
    terms["mask"] = (alpha - fg.float()).abs().mean()
    if fg.any():
        p = out["features"][0].gather(-1, view.label.clamp_min(0)[..., None])[..., 0] / alpha.clamp_min(1e-6)
        terms["label"] = -torch.log(p.clamp(1e-6, 1.0))[fg].mean()
    else:
        terms["label"] = rgb.new_zeros(())
    total = ((1 - cfg.lambda_ssim) * terms["l1"] + cfg.lambda_ssim * terms["ssim"] + cfg.lambda_depth * terms["depth"]
             + cfg.lambda_label * terms["label"] + cfg.lambda_mask * terms["mask"])
    return total, terms


# ---------------------------------------------------------------- pose refinement
def _skew(w):
    z = torch.zeros_like(w[..., 0])
    return torch.stack([z, -w[..., 2], w[..., 1], w[..., 2], z, -w[..., 0], -w[..., 1], w[..., 0], z],
                       -1).unflatten(-1, (3, 3))


class PoseRefiner(nn.Module):
    """Learnable correction per (configuration, part): R' = R · exp([w]x), t' = t + v (CLAUDE.md §7.2, for real
    captures whose poses are estimated). Configurations in `fixed` are never changed (they anchor the frame)."""

    def __init__(self, n_configs, n_parts, fixed=(0,)):
        super().__init__()
        self.delta = nn.Parameter(torch.zeros(n_configs, n_parts, 6))
        free = torch.ones(n_configs, 1, 1)
        free[list(fixed)] = 0
        self.register_buffer("free", free)

    def forward(self, r, part_T):
        d = self.delta[r] * self.free[r]
        R = part_T[:, :3, :3] @ torch.linalg.matrix_exp(_skew(d[:, :3]))
        t = part_T[:, :3, 3] + d[:, 3:]
        top = torch.cat([R, t[:, :, None]], -1)
        return torch.cat([top, part_T[:, 3:]], 1)


# ---------------------------------------------------------------- training
def make_optimizers(splats, cfg):
    lrs = {"means": cfg.lr_means, "scales": cfg.lr_scales, "quats": cfg.lr_quats, "opacities": cfg.lr_opacities,
           "sh0": cfg.lr_sh0, "shN": cfg.lr_shN, "albedo": cfg.lr_albedo, "normals": cfg.lr_normals}
    return {k: torch.optim.Adam([p], lr=lrs[k], eps=1e-15) for k, p in splats.params.items() if p.requires_grad}


def reconstruct(cap, cfg=None, device="cuda", log=print, fixed=None):
    """Optimise PartSplats + EnvMap on the training configurations of `cap`. Returns (splats, env, info) with
    info = {"history": [...], "pose_refiner": PoseRefiner or None, "seconds": float, "num_views": int}.
    fixed: PartSplats of parts that are known and kept as they are (B7: the robot links of the asset model while the
    background and objects are reconstructed from two snapshots); they are rendered (occlusion, shading of the
    loss) but never optimised, densified, reset or bounds-pruned. gsplat's own opacity/size pruning may drop a few
    (nearly transparent) ones during training (info["fixed_pruned"]); the returned splats hold `fixed` exactly."""
    cfg = cfg or ReconConfig()
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    train = [r for r, s in enumerate(cap["split"]) if s == "train"]
    views = prepare_views(cap, train, device, cfg.ground_radius, cfg.ground_center)
    if not views:
        raise ValueError("no valid training views")
    splats, bounds = init_splats(views, cap, cfg, device, fixed)
    fixed_ids = fixed_part_ids(cap, fixed).to(device) if fixed is not None else None
    n_fixed0 = int(torch.isin(splats.part_id, fixed_ids).sum()) if fixed_ids is not None else 0
    env = EnvMap(init_rgb=background_colour(views)).to(device)
    part_T_all = cap["part_T"].float().to(device)
    log(f"init: {len(splats)} Gaussians from {len(views)} views of configs {train}; {splats.counts()}")

    opts = make_optimizers(splats, cfg)
    extra = [torch.optim.Adam(env.parameters(), lr=cfg.lr_env)]
    if cfg.lr_lights > 0:
        extra.append(torch.optim.Adam(splats.lights.parameters(), lr=cfg.lr_lights))
    else:
        splats.lights.requires_grad_(False)
    refiner = None
    if cfg.refine_poses:
        refiner = PoseRefiner(len(cap["split"]), splats.num_parts, cfg.pose_fixed).to(device)
        extra.append(torch.optim.Adam(refiner.parameters(), lr=cfg.lr_pose))
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=cfg.lr_means_final ** (1.0 / cfg.iters))

    strategy = sstate = None
    if cfg.densify:
        from gsplat.strategy import DefaultStrategy
        strategy = DefaultStrategy(refine_start_iter=cfg.refine_start, refine_stop_iter=cfg.refine_stop,
                                   refine_every=cfg.refine_every, reset_every=cfg.reset_every,
                                   grow_grad2d=cfg.grow_grad2d)
        strategy.check_sanity(splats.params, opts)
        sstate = strategy.initialize_state(scene_scale=1.0)

    policy = [i for i, v in enumerate(views) if v.policy]
    rings = [i for i, v in enumerate(views) if not v.policy] or policy
    history, t0, acc, pruned = [], time.time(), {}, 0
    for step in range(cfg.iters):
        pool = policy if (policy and rng.random() < cfg.p_policy) else rings
        v = views[rng.choice(pool)]
        part_T = part_T_all[v.config]
        if refiner is not None:
            part_T = refiner(v.config, part_T)
        W, H = v.size
        out = render(splats, part_T, v.viewmat[None], v.K[None], W, H, features=splats.part_onehot(), env=env,
                     backend=cfg.backend)
        if strategy is not None:
            if out["meta"].get("backend") != "gsplat":
                raise RuntimeError("densification needs the gsplat backend (CUDA); set densify=False otherwise")
            strategy.step_pre_backward(splats.params, opts, sstate, step, out["meta"])
        loss, terms = recon_losses(out, v, cfg)
        loss.backward()
        frozen = torch.isin(splats.part_id, fixed_ids) if fixed_ids is not None else None
        if frozen is not None:
            freeze_grads(splats.params, out["meta"], frozen)
        for o in list(opts.values()) + extra:
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        if strategy is not None:
            strategy.step_post_backward(splats.params, opts, sstate, step, out["meta"], packed=False)
        if bounds is not None and ((step + 1) % cfg.refine_every == 0 or step + 1 == cfg.iters):
            out_mask = outside_bounds(splats.params, *bounds)
            if out_mask.any():
                remove(splats.params, opts, sstate if sstate is not None else {}, out_mask)
                pruned += int(out_mask.sum())
        if (cfg.opacity_reset and strategy is not None and (step + 1) % cfg.reset_every == 0
                and step + 1 < cfg.refine_stop):
            reset_opacities(splats.params, opts, cfg.opacity_reset_value,
                            None if fixed_ids is None else ~torch.isin(splats.part_id, fixed_ids))
        for k, val in {"loss": loss, **terms}.items():
            acc[k] = acc.get(k, 0.0) + float(val)
        acc["psnr"] = acc.get("psnr", 0.0) + psnr(out["rgb"][0].detach().clamp(0, 1), v.rgb.float() / 255.0)
        if (step + 1) % cfg.log_every == 0 or step + 1 == cfg.iters:
            n = cfg.log_every if (step + 1) % cfg.log_every == 0 else (step + 1) % cfg.log_every
            row = {"step": step + 1, "num_gaussians": len(splats), "pruned_out_of_bounds": pruned,
                   "seconds": round(time.time() - t0, 1), **{k: round(a / n, 5) for k, a in acc.items()}}
            history.append(row)
            log(row)
            acc = {}
    info = {"history": history, "pose_refiner": refiner, "seconds": time.time() - t0, "num_views": len(views),
            "train_configs": train, "pruned_out_of_bounds": pruned}
    if fixed_ids is not None:
        # frozen Gaussians never change, but gsplat's opacity/size pruning may have dropped a few (nearly transparent)
        # ones: put the fixed parts back exactly as given
        frozen = torch.isin(splats.part_id, fixed_ids)
        info["fixed_pruned"] = n_fixed0 - int(frozen.sum())
        rest = type(splats)({k: v.detach()[~frozen] for k, v in splats.params.items()}, **splats._config())
        rest.lights.load_state_dict(splats.lights.state_dict())
        splats = type(splats).merge(rest, fixed.to(device))
    return splats, env, info


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def render_view(splats, env, part_T, viewmat, K, width, height, backend="auto"):
    """One camera: rgb [H,W,3] in [0,1], alpha [H,W], depth [H,W], part label [H,W] (IGNORE where alpha < 0.5)."""
    out = render(splats, part_T, viewmat[None], K[None], width, height, features=splats.part_onehot(), env=env,
                 backend=backend)
    alpha = out["alpha"][0, ..., 0]
    label = torch.where(alpha > 0.5, out["features"][0].argmax(-1), torch.full_like(alpha, IGNORE, dtype=torch.long))
    return {"rgb": out["rgb"][0].clamp(0, 1), "alpha": alpha, "depth": out["depth"][0, ..., 0], "label": label}


def floater_mask(o, view, background_ids, min_gap=0.01, min_err=0.15, edge=2):
    """Pixels where the capture sees background (table/ground) but the render puts something visibly wrong at least
    `min_gap` m in front of it: rendered alpha > 0.5, rendered depth < captured depth - min_gap, and max-channel
    colour error > min_err. These are stray Gaussians floating above the table (a policy could mistake a red one for
    a cube). Pixels within `edge` px of a robot/object pixel in the capture are excluded: there the error is
    silhouette bleed, not a floater."""
    bg = torch.zeros_like(view.label, dtype=torch.bool)
    for i in background_ids:
        bg |= view.label == i
    thing = (~bg & (view.label != IGNORE)).float()[None, None]
    near = F.max_pool2d(thing, 2 * edge + 1, stride=1, padding=edge)[0, 0] > 0
    gt = view.rgb.float() / 255.0
    err = (o["rgb"] - gt).abs().amax(-1)
    return (bg & ~near & (view.depth > 0) & (o["alpha"] > 0.5) & (o["depth"] < view.depth - min_gap)
            & (err > min_err))


@torch.no_grad()
def evaluate(splats, env, cap, configs, device, cfg=None, cameras=None, backend="auto"):
    """Per-view metrics on the given configurations: PSNR, SSIM (full image, EnvMap included), mask IoU (rendered
    alpha > 0.5 vs labelled pixels), label accuracy (labelled pixels whose rendered label is correct; pixels the
    render leaves empty count as wrong) and floater pixels (`floater_mask`)."""
    cfg = cfg or ReconConfig()
    views = prepare_views(cap, configs, device, cfg.ground_radius, cfg.ground_center, cameras)
    part_T_all = cap["part_T"].float().to(device)
    background = [i for i, k in enumerate(cap["part_kinds"]) if k == "background"]
    rows = []
    for v in views:
        W, H = v.size
        o = render_view(splats, env, part_T_all[v.config], v.viewmat, v.K, W, H, backend)
        gt = v.rgb.float() / 255.0
        fg = v.label != IGNORE
        fr = o["label"] != IGNORE
        rows.append({"config": v.config, "camera": v.camera, "policy": v.policy, "size": H,
                     "psnr": psnr(o["rgb"], gt), "ssim": float(ssim(o["rgb"], gt)),
                     "mask_iou": float((fg & fr).sum() / (fg | fr).sum().clamp_min(1)),
                     "label_acc": float((o["label"][fg] == v.label[fg]).float().mean()) if fg.any() else math.nan,
                     "floater_px": int(floater_mask(o, v, background).sum())})
    return rows


def summarize(rows):
    """Mean metrics per camera group: each policy camera by name, and 'rings' (capture-resolution ring views)."""
    groups = {}
    for r in rows:
        groups.setdefault(r["camera"] if r["policy"] else "rings", []).append(r)
    out = {}
    for g, rs in groups.items():
        out[g] = {k: sum(r[k] for r in rs) / len(rs) for k in ("psnr", "ssim", "mask_iou", "label_acc")}
        out[g]["min_psnr"] = min(r["psnr"] for r in rs)
        out[g]["floater_px"] = sum(r.get("floater_px", 0) for r in rs)
        out[g]["views"] = len(rs)
    return out
