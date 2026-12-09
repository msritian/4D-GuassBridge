"""C6 part 4: filters and selection of sampled motions (CLAUDE.md §8.3 "Filter", "Diversity selection").

Filters (each returns [B] bool, True = keep; their rejection rates are metrics, §10.1):
    grasp projection  guidance/attach.project_attachment (release error <= 1 cm, moved objects were carried)
    penetration       max excess penetration <= 5 mm (guidance/collision.SceneSpheres)
    joint limits      every arm joint inside its limits (the motion format scales them to [-1, 1]). The finger is clamped
                      into [-1, 1] first: it is fully open (+1) for most of every motion and samples overshoot by up to
                      ~0.03 (0.6 mm), which the gripper controller clips anyway; rejecting that removed ~94% of samples
                      (StackCube test, 2026-12-08)
    jerk              mean squared jerk <= a ceiling (the 99th percentile of the training data, §8.3); optional

Selection among the accepted samples of one start, by ADE between their tracks (TCP + objects, eval/metrics):
    medoid            the most typical samples first (smallest mean ADE to the others). A6 (progress.md) found that
                      Diffusion Policy at small N learns far better from one consistent strategy per start than from
                      varied motions (+80 vs +29 points), so downstream data takes the medoid.
    farthest          farthest-point order starting at the medoid: maximum diversity (motion-quality metrics, §10.1).
"""
import torch

from gaussbridge.eval import metrics as M

PEN_MAX = 0.005          # m, §8.3
JOINT_TOL = 1e-3         # in the [-1, 1] joint scale (≈ 3 mrad on a 5.8 rad range)


def joint_limits_ok(x, tol=JOINT_TOL):
    """[B, N, E, F] motions -> [B] bool: arm joints (robot features 0-6) within [-1, 1] at every step."""
    return (x[:, :, 0, :7].abs() <= 1 + tol).all(-1).all(-1)


def clamp_finger(x):
    """Clamp the finger feature (robot feature 7) into [-1, 1], in place; returns x."""
    x[:, :, 0, 7].clamp_(-1, 1)
    return x


def medoid_order(dist):
    """dist [S, S] pairwise distances -> indices sorted by mean distance to the others (most typical first)."""
    S = dist.shape[0]
    if S == 1:
        return torch.zeros(1, dtype=torch.long, device=dist.device)
    return (dist.sum(1) / (S - 1)).argsort()


def farthest_order(dist, first=None):
    """Farthest-point order over [S, S] distances: start at `first` (default the medoid), then repeatedly the sample
    farthest from all chosen so far."""
    S = dist.shape[0]
    first = int(medoid_order(dist)[0]) if first is None else first
    order, gap = [first], dist[first].clone()
    for _ in range(S - 1):
        gap[order] = -1
        nxt = int(gap.argmax())
        order.append(nxt)
        gap = torch.minimum(gap, dist[nxt])
    return torch.tensor(order, device=dist.device)


def select(tracks, accepted, k, mode="medoid"):
    """Pick up to k accepted samples. tracks [S, N, P, 3], accepted [S] bool. Returns indices into the S samples."""
    idx = accepted.nonzero().flatten()
    if len(idx) == 0:
        return idx
    dist = M.pairwise_ade(tracks[idx], tracks[idx])
    order = medoid_order(dist) if mode == "medoid" else farthest_order(dist)
    return idx[order[:k]]


def filter_motions(x, known, n_objects, fk, scene, duration, jerk_max=None):
    """Run every filter on sampled motions x [B, N, E, F] (as the sampler returns them).

    Returns (x_projected, accepted [B] bool, tracks [B, N, P, 3], report {name: [B] bool or values}). Filters see the projected
    motion, which is what gets exported."""
    xp, ok_proj, _ = project_attachment_(x, known, n_objects, fk)
    xp = clamp_finger(xp.clone())
    pen = scene.max_penetration(xp)
    tracks = M.motion_tracks(xp, n_objects, fk)
    jerk = M.mean_squared_jerk(tracks, duration)
    rep = {"projection": ok_proj, "penetration": pen <= PEN_MAX, "joint_limits": joint_limits_ok(xp),
           "jerk": jerk <= jerk_max if jerk_max is not None else torch.ones_like(ok_proj),
           "pen_m": pen, "jerk_value": jerk}
    accepted = rep["projection"] & rep["penetration"] & rep["joint_limits"] & rep["jerk"]
    return xp, accepted, tracks, rep


def project_attachment_(x, known, n_objects, fk):
    from gaussbridge.guidance.attach import project_attachment  # FK-heavy import kept local
    return project_attachment(x, known, n_objects, fk)
