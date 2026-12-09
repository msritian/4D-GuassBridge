"""A6: Episodes (planner demos or generated motions) -> ManiSkill-format Diffusion Policy demos (h5 + json) with
pd_ee_delta_pos actions, re-simulated like ManiSkill's own conversion, rgb from any renderer (CLAUDE.md §9). Same keys,
shapes and dtypes as a demo converted by `replay_trajectory -o rgb -c pd_ee_delta_pos` (env_states left out: DP
doesn't read them)."""
import json

import h5py
import numpy as np
import torch

from gaussbridge import geometry as G

EE_DELTA_LIMIT = 0.1  # m: Panda pd_ee_delta_pos pos_lower/upper (ManiSkill v3.0.1), action 1 = 10 cm
# Look-ahead of the re-simulation in control steps: the PD-controlled arm lags its target by ~1.5 steps. Calibrated by
# closed-loop replay of 20 canonical PickCube demos (A6, progress.md): 2.5 keeps the simulated TCP 0.9 mm from the
# motion on average (1: 7.3 mm, 4: 6.8 mm; all 20/20 succeed) and matches ManiSkill's own label size.
LEAD = 2.5


def lead_positions(p, lead):
    """p [L+1, 3] -> p at time t + lead for t = 0..L-1 (linear interpolation, clamped at the last state)."""
    t = np.minimum(np.arange(len(p) - 1) + lead, len(p) - 1)
    return np.stack([np.interp(t, np.arange(len(p)), p[:, i]) for i in range(3)], 1)


def to_numpy(obs):
    """Nested ManiSkill obs (torch, batch of 1) -> nested numpy without the batch dimension."""
    if isinstance(obs, dict):
        return {k: to_numpy(v) for k, v in obs.items()}
    return obs[0].cpu().numpy()


def _stack(obs):
    return {k: _stack([o[k] for o in obs]) for k in obs[0]} if isinstance(obs[0], dict) else np.stack(obs)


def resimulate(env, ep, fk, hold=10):
    """Drive the simulator along an Episode's motion under pd_ee_delta_pos, as ManiSkill converts demos: from
    env.reset(seed), each step aims at the motion's TCP LEAD steps ahead of where the arm is, with the motion's
    gripper command; after the last step, hold the end pose until success (at most `hold` steps).
    env: obs_mode="rgb", control_mode="pd_ee_delta_pos". Returns (actions [T,4] as applied, obs [T+1,...] = the env's
    own observations, the simulated Episode (for rendering), task success). The states are the simulator's, so they
    are the ones a policy meets in evaluation (A6: training on the motion's own states cost ~30 points)."""
    from gaussbridge.sim.extract import attached_mask
    from gaussbridge.trajectory import Episode
    u = env.unwrapped
    obs = [to_numpy(env.reset(seed=ep.meta["seed"])[0])]
    err = np.abs(obs[0]["agent"]["qpos"] - ep.robot_qpos[0]).max()
    if err > 1e-3:  # generated motions start from reset(seed) too; anything else means a wrong seed
        raise ValueError(f"seed {ep.meta['seed']}: start qpos differs from reset(seed) by {err:.4f} rad")
    p = fk.tcp_pose(ep.robot_qpos, ep.base_pose)[:, :3, 3].double().numpy()
    R_base = G.pose7_to_matrix(torch.as_tensor(ep.base_pose, dtype=torch.float64)).numpy()[:3, :3]
    tgt, L = lead_positions(p, LEAD), len(p) - 1

    def objs():
        return np.stack([getattr(u, n).pose.raw_pose[0].numpy() for n in ep.obj_names])

    acts, obj, tcp = [], [objs()], [u.agent.tcp.pose.p[0].numpy()]
    for t in range(L + hold):
        d = ((tgt[t] if t < L else p[-1]) - tcp[-1]) @ R_base  # world -> root frame
        a = np.r_[np.clip(d / EE_DELTA_LIMIT, -1, 1), ep.gripper_cmd[min(t, L - 1)]].astype(np.float32)
        o, _, _, _, info = env.step(a)
        acts.append(a), obs.append(to_numpy(o)), obj.append(objs()), tcp.append(u.agent.tcp.pose.p[0].numpy())
        if t >= L - 1 and info["success"].item():
            break
    acts, obs = np.stack(acts), _stack(obs)
    qpos, grip = obs["agent"]["qpos"], np.r_[acts[:, -1], acts[-1, -1]]
    obj, tcp = np.stack(obj).astype(np.float32), np.stack(tcp)
    sim_ep = Episode(qpos, grip.astype(np.float32), obj, attached_mask(grip, qpos[:, 7], obj[..., :3], tcp),
                     ep.base_pose, ep.obj_names, {**ep.meta, "source": f"resim:{ep.meta.get('source', '')}"},
                     ep.control_freq)
    return acts, obs, sim_ep, bool(info["success"].item())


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
            L, ok = len(act), ep.meta.get("resim_success", True)
            assert len(obs["agent"]["qpos"]) == L + 1
            _write(g, {"actions": act, "obs": obs, "terminated": np.zeros(L, bool), "truncated": np.zeros(L, bool),
                       "success": (np.arange(L) == L - 1) & ok})
            seed = ep.meta["seed"]
            episodes.append({"episode_id": i, "episode_seed": seed, "control_mode": info["env_info"]["env_kwargs"]
                             ["control_mode"], "elapsed_steps": L, "reset_kwargs": {"options": None, "seed": seed},
                             "success": ok, "source": ep.meta.get("source", "gaussbridge")})
    out = {**info, "episodes": episodes}
    with open(str(path).removesuffix(".h5") + ".json", "w") as f:
        json.dump(out, f, indent=2)
