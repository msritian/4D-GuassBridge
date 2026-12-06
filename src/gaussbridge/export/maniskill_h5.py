"""A6: Episodes (planner demos or generated motions) -> ManiSkill-format Diffusion Policy demos (h5 + json) with
pd_ee_delta_pos actions and rgb from any renderer (CLAUDE.md §9). Same keys, shapes and dtypes as a demo converted by
`replay_trajectory -o rgb -c pd_ee_delta_pos` (env_states left out: DP doesn't read them)."""
import json

import h5py
import numpy as np
import torch

from gaussbridge import geometry as G

EE_DELTA_LIMIT = 0.1  # m: Panda pd_ee_delta_pos pos_lower/upper (ManiSkill v3.0.1), action 1 = 10 cm
# Look-ahead of the labels in control steps: the PD-controlled arm lags its target by ~1.5 steps. Calibrated by
# closed-loop replay of 20 canonical PickCube demos (A6, progress.md): 2.5 keeps the simulated TCP 0.9 mm from the
# demo on average (1: 7.3 mm, 4: 6.8 mm; all 20/20 succeed) and matches ManiSkill's own label size.
LEAD = 2.5


def lead_positions(p, lead):
    """p [L+1, 3] -> p at time t + lead for t = 0..L-1 (linear interpolation, clamped at the last state)."""
    t = np.minimum(np.arange(len(p) - 1) + lead, len(p) - 1)
    return np.stack([np.interp(t, np.arange(len(p)), p[:, i]) for i in range(3)], 1)


def ee_delta_actions(ep, fk, lead=LEAD):
    """pd_ee_delta_pos actions [L, 4]: TCP displacement from state t to time t + lead (fractional, clamped at the end)
    in the robot root frame, normalised by EE_DELTA_LIMIT and clipped to [-1, 1], + gripper command. The controller
    targets measured TCP + delta and the arm covers only part of that per step (PD lag), so the label leads."""
    T = fk.tcp_pose(ep.robot_qpos, ep.base_pose).double().numpy()  # [L+1, 4, 4] world
    R_base = G.pose7_to_matrix(torch.as_tensor(ep.base_pose, dtype=torch.float64)).numpy()[:3, :3]
    p = T[:, :3, 3]
    d = (lead_positions(p, lead) - p[:-1]) @ R_base  # world displacement -> root frame (row-vector form of R^T d)
    arm = np.clip(d / EE_DELTA_LIMIT, -1, 1)
    return np.concatenate([arm, ep.gripper_cmd[:-1, None]], 1).astype(np.float32)


def to_numpy(obs):
    """Nested ManiSkill obs (torch, batch of 1) -> nested numpy without the batch dimension."""
    if isinstance(obs, dict):
        return {k: to_numpy(v) for k, v in obs.items()}
    return obs[0].cpu().numpy()


def episode_obs(ep, fk, obs0, rgb):
    """Observations [L+1, ...] in the layout of `obs0` (the env's obs after reset(seed), from to_numpy).
    agent: qpos from the episode, qvel by central differences; extra: tcp_pose (FK), is_grasped (§5 attached rule),
    goal_pos (constant, from obs0); sensor_param: fixed cameras repeated; sensor_data rgb = `rgb`
    {uid: u8 [L+1,H,W,3]}."""
    n = len(ep.robot_qpos)
    qpos = ep.robot_qpos.astype(np.float32)
    extra = {}
    for k, v in obs0["extra"].items():
        if k == "tcp_pose":
            x = G.matrix_to_pose7(fk.tcp_pose(qpos, ep.base_pose)).numpy()
        elif k == "is_grasped":
            x = ep.attached.any(1)
        elif k == "goal_pos":
            x = np.repeat(v[None], n, 0)
        else:
            raise KeyError(f"no rule for extra obs {k!r}")
        extra[k] = x.astype(v.dtype)
    for uid, p in obs0["sensor_param"].items():
        if uid not in rgb:
            raise KeyError(f"no frames for camera {uid!r}")
        if "hand" in uid:  # ponytail: fixed cameras only (PickCube); a hand camera's params follow FK per step
            raise NotImplementedError("moving cameras")
    return {
        "agent": {"qpos": qpos, "qvel": np.gradient(qpos, 1 / ep.control_freq, axis=0).astype(np.float32)},
        "extra": extra,
        "sensor_param": {uid: {k: np.repeat(v[None], n, 0) for k, v in p.items()}
                         for uid, p in obs0["sensor_param"].items()},
        "sensor_data": {uid: {"rgb": np.asarray(rgb[uid], dtype=np.uint8)} for uid in obs0["sensor_param"]},
    }


def _write(group, d):
    for k, v in d.items():
        if isinstance(v, dict):
            _write(group.create_group(k), v)
        else:
            group.create_dataset(k, data=v, compression="gzip" if k == "rgb" else None)


def write_h5(path, items, template_json):
    """items: [(Episode, actions [L,A], obs)] -> <path>.h5 + .json. env_info is copied from a real converted demo
    file's json (`template_json`), so the env DP builds for evaluation is the same as for real demos."""
    info = json.loads(open(template_json).read())
    episodes = []
    with h5py.File(path, "w") as f:
        for i, (ep, act, obs) in enumerate(items):
            g = f.create_group(f"traj_{i}")
            L = len(act)
            assert len(obs["agent"]["qpos"]) == L + 1
            _write(g, {"actions": act, "obs": obs, "terminated": np.zeros(L, bool), "truncated": np.zeros(L, bool),
                       "success": np.arange(L) == L - 1})
            seed = ep.meta["seed"]
            episodes.append({"episode_id": i, "episode_seed": seed, "control_mode": info["env_info"]["env_kwargs"]
                             ["control_mode"], "elapsed_steps": L, "reset_kwargs": {"options": None, "seed": seed},
                             "success": True, "source": ep.meta.get("source", "gaussbridge")})
    out = {**info, "episodes": episodes}
    with open(str(path).removesuffix(".h5") + ".json", "w") as f:
        json.dump(out, f, indent=2)
