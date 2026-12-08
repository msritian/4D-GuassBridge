"""B5 tests (CPU, dense rasteriser): per-step part poses of an Episode, policy-camera viewmats, episode rendering,
scene.json round trip. The comparison with ManiSkill renders is scripts/eval_render.py."""
import json
import math

import numpy as np
import torch

from gaussbridge import geometry as G
from gaussbridge.gs.recon import scene_info
from gaussbridge.gs.render import camera_viewmats, episode_part_T, load_scene, render_episode
from gaussbridge.gs.splats import init_from_points
from gaussbridge.sim.kinematics import PandaFK
from gaussbridge.trajectory import Episode

PARTS = ["panda_link0", "panda_hand", "panda_hand_tcp", "table-workspace", "cube"]
KINDS = ["robot", "robot", "robot", "background", "object"]


def _splats():
    g = torch.Generator().manual_seed(0)
    pts = (torch.rand(200, 3, generator=g) - 0.5) * 0.04
    pid = torch.tensor([0, 1, 3, 4]).repeat_interleave(50)  # panda_hand_tcp has no Gaussians
    return init_from_points(pts, torch.rand(200, 3, generator=g), pid, PARTS, KINDS, init_opacity=0.9,
                            scale_clamp=(0.003, 0.006))


def _episode(T=4):
    qpos = np.tile(np.array([0, np.pi / 8, 0, -5 * np.pi / 8, 0, 3 * np.pi / 4, np.pi / 4, 0.04, 0.04], np.float32),
                   (T, 1))
    qpos[:, 0] = np.linspace(0, 0.6, T)
    obj = np.zeros((T, 1, 7), np.float32)
    obj[:, 0, 0] = np.linspace(0.0, 0.1, T)
    obj[:, 0, 2] = 0.02
    obj[:, 0, 3] = 1.0
    return Episode(qpos, np.ones(T, np.float32), obj, np.zeros((T, 1), bool),
                   np.array([-0.615, 0, 0, 1, 0, 0, 0], np.float32), ["cube"],
                   {"env_id": "StackCube-v1", "robot_uid": "panda_wristcam", "seed": 0})


def _scene():
    table = torch.eye(4)
    table[:3, 3] = torch.tensor([-0.12, 0.0, -0.92])
    K = G.fov_to_K(math.pi / 2, 32, 32)
    return {"task": "StackCube-v1", "robot_uid": "panda_wristcam", "static_part_T": {"table-workspace": table},
            "cameras": {"base_camera": {"K": K, "width": 32, "height": 32,
                                        "viewmat": G.look_at_viewmat((0.3, 0.0, 0.6), (-0.1, 0.0, 0.1))},
                        "hand_camera": {"K": K, "width": 32, "height": 32, "mount": "hand_camera"}}}


def test_episode_part_T_uses_fk_objects_and_static_poses():
    s, ep, scene = _splats(), _episode(), _scene()
    fk = PandaFK("panda_wristcam")
    T = episode_part_T(s, scene, ep, fk)
    assert T.shape == (4, len(PARTS), 4, 4)
    hand = fk.link_poses(torch.as_tensor(ep.robot_qpos), torch.as_tensor(ep.base_pose), ["panda_hand"])["panda_hand"]
    assert torch.allclose(T[:, 1], hand, atol=1e-6)
    assert torch.allclose(T[:, 4], G.pose7_to_matrix(torch.as_tensor(ep.obj_pose[:, 0])), atol=1e-6)
    assert torch.equal(T[:, 3], scene["static_part_T"]["table-workspace"].expand(4, 4, 4))
    assert not torch.allclose(T[0, 1], T[-1, 1])  # the arm moves (joint 1 sweeps 0.6 rad)


def test_camera_viewmats_fixed_and_hand():
    ep, scene = _episode(), _scene()
    fk = PandaFK("panda_wristcam")
    vm = camera_viewmats(scene, ep, fk)
    assert torch.equal(vm["base_camera"][2], scene["cameras"]["base_camera"]["viewmat"])
    assert torch.allclose(vm["hand_camera"], fk.hand_camera_viewmat(torch.as_tensor(ep.robot_qpos)), atol=1e-6)
    assert list(camera_viewmats(scene, ep, fk, cameras=["base_camera"])) == ["base_camera"]


def test_render_episode_shapes_and_moving_object():
    s, ep, scene = _splats(), _episode(), _scene()
    out = render_episode(s, scene, ep, steps=[0, 3], depth=True, labels=True, backend="dense")
    assert set(out) == {"base_camera", "hand_camera"}
    b = out["base_camera"]
    assert b["rgb"].shape == (2, 32, 32, 3) and b["rgb"].dtype == torch.uint8
    assert b["depth"].shape == (2, 32, 32) and b["label"].dtype == torch.int16
    cube = PARTS.index("cube")
    assert (b["label"] == cube).any()
    c0, c1 = ((b["label"][i] == cube).nonzero().float().mean(0) for i in (0, 1))
    assert (c0 - c1).norm() > 1.0  # the cube moved 10 cm along x: its pixels moved


def test_scene_info_round_trip(tmp_path):
    R = 3
    vm_fixed = G.look_at_viewmat((0.3, 0.0, 0.6), (-0.1, 0.0, 0.1))
    hand = torch.stack([G.look_at_viewmat((0.1 * r, 0.0, 0.5), (0.0, 0.0, 0.0)) for r in range(R)])
    K = G.fov_to_K(math.pi / 2, 16, 16)
    cam = lambda vm: {"rgb": torch.zeros(R, 16, 16, 3, dtype=torch.uint8), "viewmat": vm, "K": K}
    part_T = torch.eye(4).repeat(R, 3, 1, 1)
    part_T[:, 0, 0, 3] = torch.arange(R).float()  # the robot link moves, the table does not
    cap = {"part_names": ["panda_link0", "table-workspace", "cube"], "part_kinds": ["robot", "background", "object"],
           "part_T": part_T, "meta": {"task": "StackCube-v1", "robot_uid": "panda_wristcam", "rings": [{"name": "wide"}]},
           "cameras": {"base_camera": cam(vm_fixed.expand(R, 4, 4)), "hand_camera": cam(hand),
                       "wide_e20_a00": cam(vm_fixed.expand(R, 4, 4))}}
    info = scene_info(cap)
    assert list(info["cameras"]) == ["base_camera", "hand_camera"]  # ring cameras dropped
    assert info["cameras"]["hand_camera"]["mount"] == "hand_camera" and "viewmat" not in info["cameras"]["hand_camera"]
    assert list(info["static_part_T"]) == ["table-workspace"]
    (tmp_path / "scene.json").write_text(json.dumps(info), encoding="utf-8")
    scene = load_scene(tmp_path / "scene.json")
    assert torch.allclose(scene["cameras"]["base_camera"]["viewmat"], vm_fixed)
    assert torch.allclose(scene["cameras"]["hand_camera"]["K"], K)


# ---------------------------------------------------------------- B6: flow, tracks, novel cameras
def _static_robot_episode(T=3, dx=0.03):
    """Robot still, cube translating dx per step along x."""
    ep = _episode(T)
    ep.robot_qpos[:] = ep.robot_qpos[0]
    ep.obj_pose[:, 0, 0] = np.arange(T) * dx
    return ep


def test_flow_of_a_translating_cube_and_a_still_robot():
    from gaussbridge.gs.render import project_clamped
    s, scene = _splats(), _scene()
    dx = 0.03
    ep = _static_robot_episode(dx=dx)
    out = render_episode(s, scene, ep, cameras=["base_camera"], labels=True, flow=True, backend="dense")["base_camera"]
    assert out["flow"].shape == (3, 32, 32, 2) and out["scene_flow"].shape == (3, 32, 32, 3)
    cube, hand = PARTS.index("cube"), PARTS.index("panda_hand")
    lab, sf, fl = out["label"][0], out["scene_flow"][0], out["flow"][0]
    on_cube = lab == cube
    assert on_cube.sum() > 5
    # every cube Gaussian moves by exactly (dx, 0, 0): the alpha-normalised scene flow is dx wherever only cube
    # Gaussians are blended; part-boundary pixels mix in the table/robot, so test the median
    assert torch.allclose(sf[on_cube].median(0).values, torch.tensor([dx, 0.0, 0.0]), atol=0.1 * dx)
    # optical flow = the cube Gaussians' projected displacement (base camera fixed)
    vm, K = scene["cameras"]["base_camera"]["viewmat"], scene["cameras"]["base_camera"]["K"]
    mu = s.params["means"][s.part_id == cube] + torch.tensor([0.0, 0.0, 0.02])
    duv = project_clamped(mu + torch.tensor([dx, 0.0, 0.0]), vm, K)[0] - project_clamped(mu, vm, K)[0]
    med = fl[on_cube].median(0).values
    assert (med - duv.median(0).values).norm() < 0.15 * duv.norm(dim=-1).median()
    # the robot does not move: no flow on its pixels; the last state has no next state: zero everywhere
    on_hand = lab == hand
    if on_hand.any():
        assert fl[on_hand].abs().max() < 1e-4 and sf[on_hand].abs().max() < 1e-6
    assert out["flow"][-1].abs().max() == 0 and out["valid"][0].any()


def test_episode_tracks_positions_projection_and_occlusion():
    from gaussbridge.gs.render import episode_tracks
    s, scene = _splats(), _scene()
    ep = _static_robot_episode()
    pts = {"cube": torch.tensor([[0.0, 0.0, 0.02], [0.01, -0.01, 0.0]])}
    tr = episode_tracks(s, scene, ep, pts, cameras=["base_camera"])
    assert tr["xyz"].shape == (3, 2, 3) and tr["part"].tolist() == [PARTS.index("cube")] * 2
    Tc = G.pose7_to_matrix(torch.as_tensor(ep.obj_pose[:, 0]))
    assert torch.allclose(tr["xyz"][:, 0], Tc[:, :3, 3] + Tc[:, :3, :3] @ pts["cube"][0], atol=1e-6)
    vm, K = scene["cameras"]["base_camera"]["viewmat"], scene["cameras"]["base_camera"]["K"]
    uv, z = G.project(tr["xyz"], vm, K)
    b = tr["base_camera"]
    assert torch.allclose(b["uv"], uv, atol=1e-4) and torch.allclose(b["z"], z, atol=1e-6) and b["vis"].all()
    # occlusion: a depth map equal to the points' depth keeps them visible, one 5 cm nearer hides them
    for off, expect in ((0.0, True), (-0.05, False)):
        depth = b["z"].max().expand(3, 32, 32).clone()
        depth[:] = b["z"][:, :1, None] + off  # point 0's depth everywhere
        r = {"base_camera": {"depth": depth}}
        vis = episode_tracks(s, scene, ep, {"cube": pts["cube"][:1]}, renders=r)["base_camera"]["vis"]
        assert bool(vis.all()) is expect


def test_track_points_lie_on_the_rendered_surface():
    from gaussbridge.gs.render import track_points
    s = _splats()
    pts = track_points(s, n=16, backend="dense")
    assert set(pts) == {"panda_link0", "panda_hand", "cube"}  # moving parts with Gaussians (not tcp, not table)
    assert all(p.shape == (16, 3) for p in pts.values())
    assert pts["cube"].abs().max() < 0.04  # within the cube's Gaussians (±2 cm + their size)


def test_orbit_cameras_look_at_the_centre():
    from gaussbridge.gs.render import orbit_cameras
    cams = orbit_cameras(4, center=(-0.15, 0.0, 0.15), size=64)
    assert list(cams) == ["orbit_0", "orbit_1", "orbit_2", "orbit_3"]
    for c in cams.values():
        uv, z = G.project(torch.tensor([[-0.15, 0.0, 0.15]]), c["viewmat"], c["K"])
        assert torch.allclose(uv, torch.tensor([[32.0, 32.0]]), atol=1e-3) and abs(float(z) - 1.1) < 1e-4
    eye = G.viewmat_to_campos(cams["orbit_0"]["viewmat"])
    assert eye[0] > -0.15 and abs(float(eye[1])) < 1e-6  # azimuth 0 = +x side
