"""A6: re-simulated DP demos have the env's observation layout, solve the task and follow the motion.
Needs ManiSkill + mplib (Linux): run in docker/Dockerfile.cpu."""
import json

import h5py
import numpy as np
import pytest

pytest.importorskip("mani_skill")
import gymnasium as gym  # noqa: E402

from gaussbridge.export.maniskill_h5 import resimulate, to_numpy, write_h5  # noqa: E402
from gaussbridge.sim.extract import load_shard  # noqa: E402
from gaussbridge.sim.kinematics import PandaFK  # noqa: E402
from gaussbridge.sim.planner_gen import generate  # noqa: E402


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        out.update(_flat(v, f"{prefix}{k}/") if isinstance(v, dict) else {prefix + k: (v.shape, v.dtype)})
    return out


def test_resimulate_pickcube(tmp_path):
    generate("PickCube-v1", 30000, 1, 1, tmp_path / "shard", canonical=True)
    ep = load_shard(tmp_path / "shard")[0]
    fk = PandaFK(ep.meta["robot_uid"])
    env = gym.make("PickCube-v1", obs_mode="rgb", control_mode="pd_ee_delta_pos", sim_backend="physx_cpu",
                   render_backend="sapien_cpu", max_episode_steps=100_000)
    acts, obs, sim_ep, ok = resimulate(env, ep, fk)
    assert ok
    T = len(acts)
    assert acts.shape == (T, 4) and np.abs(acts).max() <= 1 and ep.num_steps - 2 <= T <= ep.num_steps + 10
    # one entry per state, same layout as the env's own observation (what DP's reorder_keys matches against)
    obs0 = to_numpy(env.reset(seed=ep.meta["seed"])[0])
    assert _flat(obs) == {k: ((T + 1,) + sh, dt) for k, (sh, dt) in _flat(obs0).items()}
    # the simulated arm follows the motion step by step within a few mm
    p = fk.tcp_pose(ep.robot_qpos, ep.base_pose)[:, :3, 3].numpy()
    n = min(len(p), T + 1)
    assert np.linalg.norm(obs["extra"]["tcp_pose"][:n, :3] - p[:n], axis=1).mean() < 0.003
    assert sim_ep.robot_qpos.shape == (T + 1, 9) and sim_ep.attached[-1].all()  # ends holding the cube

    (tmp_path / "t.json").write_text(json.dumps({"env_info": {"env_id": "PickCube-v1", "env_kwargs": {
        "control_mode": "pd_ee_delta_pos"}}, "episodes": []}))
    write_h5(tmp_path / "g.h5", [(sim_ep, acts, obs)], tmp_path / "t.json")
    with h5py.File(tmp_path / "g.h5") as f:
        assert f["traj_0/obs/sensor_data/base_camera/rgb"].shape == (T + 1, 128, 128, 3)
    assert json.loads((tmp_path / "g.json").read_text())["episodes"][0]["elapsed_steps"] == T

