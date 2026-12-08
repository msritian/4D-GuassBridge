"""C6 part 4: checks of guidance/select.py (CPU, no FK)."""
import torch

from gaussbridge.eval import metrics as M
from gaussbridge.guidance import select as SEL


def cluster_tracks():
    """6 constant tracks [S, N, P, 3]: four near the origin (one exactly at it) and two far outliers."""
    pts = torch.tensor([[0.0, 0, 0], [0.01, 0, 0], [-0.01, 0, 0], [0, 0.01, 0], [1.0, 0, 0], [0, -1.0, 0]])
    return pts[:, None, None, :].expand(-1, 16, 2, -1).clone()


def test_medoid_is_the_most_typical_sample():
    tr = cluster_tracks()
    dist = M.pairwise_ade(tr, tr)
    assert int(SEL.medoid_order(dist)[0]) == 0
    assert set(SEL.medoid_order(dist)[-2:].tolist()) == {4, 5}          # outliers last


def test_farthest_order_reaches_the_outliers_first():
    tr = cluster_tracks()
    order = SEL.farthest_order(M.pairwise_ade(tr, tr))
    assert int(order[0]) == 0 and set(order[1:3].tolist()) == {4, 5}
    assert sorted(order.tolist()) == list(range(6))                    # a permutation


def test_select_only_takes_accepted_samples():
    tr = cluster_tracks()
    acc = torch.tensor([False, True, True, True, True, False])
    picked = SEL.select(tr, acc, 2, "medoid")
    assert len(picked) == 2 and acc[picked].all() and 0 not in picked.tolist()
    assert len(SEL.select(tr, torch.zeros(6, dtype=torch.bool), 3)) == 0
    assert SEL.select(tr, acc, 10, "farthest").tolist()[1] == 4         # k larger than accepted: all of them


def test_joint_limits():
    x = torch.zeros(3, 128, 4, 10)
    x[1, 50, 0, 3] = 1.01                    # arm joint 4 past its limit
    x[2, 10, 0, 8] = 5.0                     # gripper command is not a joint: ignored
    assert SEL.joint_limits_ok(x).tolist() == [True, False, True]


def test_finger_overshoot_is_clamped_not_rejected():
    x = torch.zeros(2, 128, 4, 10)
    x[0, 20:60, 0, 7] = 1.03                 # fully open finger, overshoot seen in samples (0.6 mm)
    x[1, 30, 0, 7] = -1.2
    assert SEL.joint_limits_ok(x).tolist() == [True, True]
    y = SEL.clamp_finger(x.clone())
    assert y[..., 0, 7].abs().max() == 1.0 and y[0, 20, 0, 7] == 1.0 and y[1, 30, 0, 7] == -1.0
