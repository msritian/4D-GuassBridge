"""A7 figures (progress.md A5-A7: PickCube Diffusion Policy, peak success_once, mean ± std over 3 training seeds;
numbers copied from results/dp_runs.md):
  success_vs_n.png   success vs number of real demos, one line per kind of added planner demos
  motion_model.png   100 added motions from the motion model vs from the planner, simulator vs Gaussian images
usage: python scripts/plot_a7.py [out_dir]   (default results/a7)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# arm: {N real demos: (s1, s2, s3)}
ARMS = {
    "real only": {10: (1, 3, 1), 25: (5, 5, 4), 50: (45, 54, 22), 100: (81, 84, 74)},
    "+ 100 planner": {10: (88, 91, 65), 25: (88, 90, 71), 50: (93, 95, 92)},
    "+ 300 planner": {10: (98, 97, 99), 25: (96, 96, 97)},
    "+ 100 planner, Gaussian images": {10: (75, 70, 74), 25: (75, 81, 81), 50: (89, 82, 86)},
    "+ 100 varied planner": {10: (37, 30, 26), 25: (53, 50, 28), 50: (53, 63, 42)},
}
COLORS = ["#257de0", "#f47230", "#00b894", "#ee7fac", "#f2a600"]  # validated categorical slots, fixed order
MARKERS = ["o", "s", "^", "D", "v"]
TEXT, MUTED = "#191919", "#666666"


def stats(v):
    m = sum(v) / len(v)
    return m, (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5


outdir = Path(sys.argv[1] if len(sys.argv) > 1 else "results/a7")
outdir.mkdir(parents=True, exist_ok=True)
out = outdir / "success_vs_n.png"
fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
labels = []
for (name, d), c, mk in zip(ARMS.items(), COLORS, MARKERS):
    ns = sorted(d)
    m, s = zip(*(stats(d[n]) for n in ns))
    ax.fill_between(ns, [a - b for a, b in zip(m, s)], [a + b for a, b in zip(m, s)], color=c, alpha=0.10, lw=0)
    ax.plot(ns, m, color=c, lw=2, marker=mk, ms=7, mec="white", mew=1.5, label=name, zorder=3)
    labels.append([m[-1], f"{name}  {m[-1]:.0f}%  (N = {ns[-1]})", c, mk])
# direct labels in the right margin, sorted by value and pushed apart so they never overlap
labels.sort()
for i in range(1, len(labels)):
    labels[i][0] = max(labels[i][0], labels[i - 1][0] + 6)
for y, text, c, mk in labels:
    ax.plot(122, y, marker=mk, color=c, ms=6, mec="white", mew=1)
    ax.text(132, y, text, va="center", fontsize=8, color=TEXT)
ax.set_xscale("log")
ax.set_xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
ax.minorticks_off()
ax.set_xlim(8, 700)
ax.set_ylim(0, 105)
ax.set_xlabel("real demos (N)", color=TEXT)
ax.set_ylabel("success rate (%)", color=TEXT)
ax.set_title("PickCube Diffusion Policy: success vs real demos, by added demos\n"
             "mean of 3 seeds, band = ±1 std", fontsize=10, color=TEXT, loc="left")
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#bbbbbb")
ax.tick_params(colors=MUTED)
ax.legend(loc="lower right", fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(out)
print(out)

# --- motion_model.png: what the 100 added motions are, per number of real demos; bars = who drew the images
ADDED = ["nothing", "varied planner\n(model's training data)", "motion model", "consistent planner"]
GM = {  # N real demos: {added: {images: (s1, s2, s3)}}
    10: {"nothing": {"sim": (1, 3, 1)}, ADDED[1]: {"sim": (37, 30, 26)},
         "motion model": {"sim": (81, 84, 81), "gs": (36, 54, 39)},
         "consistent planner": {"sim": (88, 91, 65), "gs": (75, 70, 74)}},
    25: {"nothing": {"sim": (5, 5, 4)}, ADDED[1]: {"sim": (53, 50, 28)},
         "motion model": {"sim": (83, 90, 73), "gs": (58, 74, 51)},
         "consistent planner": {"sim": (88, 90, 71), "gs": (75, 81, 81)}},
}
IMAGES = [("sim", "simulator images", COLORS[0]), ("gs", "our Gaussian images", COLORS[1])]
fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), dpi=200, sharey=True)
w = 0.36
for ax, (n, arms) in zip(axes, GM.items()):
    for i, added in enumerate(ADDED):
        for j, (key, lab, c) in enumerate(IMAGES):
            if key not in arms[added]:
                continue
            m, s = stats(arms[added][key])
            x = i + (j - 0.5) * (w + 0.04)
            ax.bar(x, m, w, color=c, label=lab if i == 2 else None, zorder=3)
            ax.errorbar(x, m, s, color=MUTED, lw=1, capsize=3, zorder=4)
            ax.text(x, m + s + 2, f"{m:.0f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(ADDED)), ADDED, fontsize=8, color=TEXT)
    ax.set_title(f"{n} real demos + 100 added motions", fontsize=10, color=TEXT, loc="left")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED)
axes[0].set_ylabel("success rate (%)", color=TEXT)
axes[1].legend(loc="upper left", fontsize=8, frameon=False)
fig.suptitle("PickCube Diffusion Policy: motions from the motion model vs the planner\n"
             "mean of 3 seeds, whisker = ±1 std; 100 real demos alone = 80%", fontsize=10, color=TEXT,
             x=0.01, ha="left")
fig.tight_layout()
fig.savefig(outdir / "motion_model.png")
print(outdir / "motion_model.png")
