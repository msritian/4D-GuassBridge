"""A6: exported DP demos have the env's observation layout, and their ee-delta labels drive the arm along the demo.
Needs ManiSkill + mplib (Linux): run in docker/Dockerfile.cpu."""
import json

import h5py
import numpy as np
import pytest

pytest.importorskip("mani_skill")
import gymnasium as gym  # noqa: E402

from gaussbridge.export.maniskill_h5 import (EE_DELTA_LIMIT, LEAD, ee_delta_actions, episode_obs,  # noqa: E402
                                             lead_positions, to_numpy, write_h5)
from gaussbridge.sim.capture import make_policy_env, sim_render_episode  # noqa: E402
from gaussbridge.sim.extract import load_shard  # noqa: E402
from gaussbridge.sim.kinematics import PandaFK  # noqa: E402
from gaussbridge.sim.planner_gen import generate  # noqa: E402


def _tree(d, prefix=""):
    out = {}
    for k, v in d.items():
        out.update(_tree(v, f"{prefix}{k}/") if isinstance(v, dict) else {prefix + k: (v.shape, v.dtype)})
    return out


def test_export_pickcube(tmp_path):
    generate("PickCube-v1", 30000, 1, 1, tmp_path / "shard", canonical=True)
    ep = load_shard(tmp_path / "shard")[0]
    fk = PandaFK(ep.meta["robot_uid"])
    env = make_policy_env("PickCube-v1")
    obs0 = to_numpy(env.reset(seed=ep.meta["seed"])[0])
    rgb = {k: v.numpy() for k, v in sim_render_episode(env, ep).items()}
    act, obs = ee_delta_actions(ep, fk), episode_obs(ep, fk, obs0, rgb)

    # same layout as the env's own observation, one entry per state (what DP's reorder_keys matches against)
    want = {k: ((len(ep.robot_qpos),) + s, d) for k, (s, d) in _tree(obs0).items()}
    assert _tree(obs) == want
    assert act.shape == (ep.num_steps, 4) and np.abs(act).max() <= 1
    tcp = obs["extra"]["tcp_pose"][:, :3]
    np.testing.assert_allclose(tcp[0], obs0["extra"]["tcp_pose"][:3], atol=1e-4)  # FK == simulator TCP
    moving = np.linalg.norm(np.diff(tcp, axis=0), axis=1) > 1e-3
    assert (np.sum(act[:, :3] * np.diff(tcp, axis=0), 1)[moving] > 0).all()  # labels point along the motion

    (tmp_path / "t.json").write_text(json.dumps({"env_info": {"env_id": "PickCube-v1", "env_kwargs": {
        "control_mode": "pd_ee_delta_pos"}}, "episodes": []}))
    write_h5(tmp_path / "g.h5", [(ep, act, obs)], tmp_path / "t.json")
    with h5py.File(tmp_path / "g.h5") as f:
        assert f["traj_0/obs/sensor_data/base_camera/rgb"].shape == rgb["base_camera"].shape
    assert json.loads((tmp_path / "g.json").read_text())["episodes"][0]["elapsed_steps"] == ep.num_steps

    # closed loop (as a policy acts): aiming LEAD steps ahead of the demo solves the task and tracks it within mm
    sim = gym.make("PickCube-v1", obs_mode="none", control_mode="pd_ee_delta_pos", sim_backend="physx_cpu",
                   render_backend="sapien_cpu", max_episode_steps=100_000)
    sim.reset(seed=ep.meta["seed"])
    p = fk.tcp_pose(ep.robot_qpos, ep.base_pose)[:, :3, 3].double().numpy()
    tgt, gap = lead_positions(p, LEAD), []
    for t in range(ep.num_steps + 10):
        now = sim.unwrapped.agent.tcp.pose.p[0].numpy()
        gap += [np.linalg.norm(now - p[t])] if t < ep.num_steps else []
        goal = tgt[t] if t < ep.num_steps else p[-1]
        x = np.r_[np.clip((goal - now) / EE_DELTA_LIMIT, -1, 1), act[min(t, ep.num_steps - 1), 3]]
        info = sim.step(x.astype(np.float32))[4]
    assert info["success"].item() and np.mean(gap) < 0.003
