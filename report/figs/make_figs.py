"""Figures for the final report (report/main.tex).

Figure 1: three generated StackCube motions for one start/end pair (test episode 20000_00, model stack_v2), wrist
camera over time, plus the labels rendered with them (depth, part labels, optical flow) at one step.
Inputs: the 4D bundles of the gen4d CHTC run (data/chtc/gen4d_runs/, not in git; see results/gen4d/README.md).

    python report/figs/make_figs.py
"""
import colorsys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "data/chtc/gen4d_runs/StackCube-v1_20000_00_scene_stack_v2/out/4d"
OUT = Path(__file__).resolve().parent
SAMPLES = [0, 1, 7]          # three visibly different samples of the 8 kept
CAM = "hand_camera"
N_T = 6                      # time steps shown per motion
T_LABEL = 0.45               # normalised time of the label panels


def flow_to_rgb(flow, valid, max_mag=None):
    """Optical flow [H,W,2] (px) -> colour wheel (hue = direction, value = magnitude)."""
    u, v = flow[..., 0].astype(np.float32), flow[..., 1].astype(np.float32)
    mag = np.hypot(u, v)
    max_mag = max_mag or max(np.percentile(mag[valid], 99), 1e-3)
    ang = (np.arctan2(-v, -u) / np.pi + 1) / 2
    rgb = np.zeros(flow.shape[:2] + (3,), np.float32)
    for (i, j), a in np.ndenumerate(ang):
        rgb[i, j] = colorsys.hsv_to_rgb(a, min(mag[i, j] / max_mag, 1.0), 1.0)
    rgb[~valid] = 0.85
    return rgb


def label_to_rgb(label, names):
    """Part label image -> colours: robot links in greys/blues, cubes in their own colours, table tan."""
    pal = {}
    links = [n for n in names if n.startswith("panda") or n.startswith("camera")]
    cmap = plt.get_cmap("tab20")
    for k, n in enumerate(links):
        pal[n] = cmap(k % 20)[:3]
    pal.update({"table-workspace": (0.80, 0.70, 0.55), "ground": (0.6, 0.6, 0.6),
                "cubeA": (0.85, 0.1, 0.1), "cubeB": (0.1, 0.7, 0.2)})
    rgb = np.full(label.shape + (3,), 1.0, np.float32)
    for k, n in enumerate(names):
        rgb[label == k] = pal.get(n, (0, 0, 0))
    return rgb


def teaser():
    import json
    cols = N_T + 3
    fig, axes = plt.subplots(len(SAMPLES), cols, figsize=(6.9, 6.9 * len(SAMPLES) / cols * 1.07),
                             gridspec_kw=dict(wspace=0.03, hspace=0.04, width_ratios=[1] * N_T + [1] * 3))
    for r, s in enumerate(SAMPLES):
        z = np.load(RUN / f"gen_20000_0{s}.4d.npz")
        names = json.loads(str(z["part_names"]))
        rgb = z[f"{CAM}.rgb"]
        T = len(rgb)
        for c, t in enumerate(np.linspace(0, T - 1, N_T).round().astype(int)):
            axes[r, c].imshow(rgb[t])
            if r == 0:
                axes[r, c].set_title("start" if c == 0 else ("end" if c == N_T - 1 else f"t = {t / (T - 1):.1f}"),
                                     fontsize=7, pad=2)
        t = int(round(T_LABEL * (T - 1)))
        valid = z[f"{CAM}.valid"][t]
        depth = z[f"{CAM}.depth"][t].astype(np.float32)
        axes[r, N_T].imshow(np.where(valid, depth, np.nan), cmap="viridis")
        axes[r, N_T + 1].imshow(label_to_rgb(z[f"{CAM}.label"][t], names))
        axes[r, N_T + 2].imshow(flow_to_rgb(z[f"{CAM}.flow"][t], valid))
        axes[r, 0].set_ylabel(f"sample {r + 1}\n{T / 20:.1f} s", fontsize=7)
        if r == 0:
            for c, name in zip(range(N_T, cols), ["depth", "part labels", "optical flow"]):
                axes[r, c].set_title(name, fontsize=7, pad=2)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.3)
    for r in range(len(SAMPLES)):     # gap between rgb and label panels
        for c in range(N_T, cols):
            p = axes[r, c].get_position()
            axes[r, c].set_position([p.x0 + 0.012, p.y0, p.width, p.height])
    fig.savefig(OUT / "teaser.pdf", bbox_inches="tight", pad_inches=0.01, dpi=300)
    fig.savefig(OUT / "teaser.png", bbox_inches="tight", pad_inches=0.01, dpi=200)


if __name__ == "__main__":
    teaser()
