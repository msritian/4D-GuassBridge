# Start + end -> generated 4D trajectories (B6, 2026-12-08)

One folder per test episode (`<task>_<episode>_scene_<motion model>`), produced by `chtc/gen4d.sh` on CHTC
(cluster 9323596, commit 6208cd7). Numbers and readings: progress.md, "B6 + 4D generation" -> "Results".

Pipeline per episode: start + end snapshots (ManiSkill, 53-54 cameras) -> world rebuilt as part Gaussians (robot from
the asset, `scripts/scene_mode.py`) -> 32 motions from Shivam's model (`pick_v2` / `stack_v2`, object goal, lambda 0)
-> filters -> 8 most different kept -> every motion rendered from the policy cameras + 2 novel views
(`scripts/render_4d.py`) -> labels checked against ManiSkill (`scripts/eval_labels.py`).

| file | what it is |
|---|---|
| `snapshots_start_end.jpg` | the inputs: start (top row) and end (bottom row) from the policy camera(s), 5 wide-ring and 1 close-ring views (re-rendered on a laptop; identical states and cameras) |
| `grid.mp4` | the outputs: row 1 = planner reference, rows 2-9 = the 8 generated motions; columns = policy camera(s), then 2 novel orbit views; shorter motions hold their last frame |
| `motions.gif` | (PickCube and StackCube 20000_00 only) the 9 motions of `grid.mp4` from one novel view as a looping 3 x 3 grid, for the top-level README (`scripts/gen4d_gif.py`) |
| `paths.png` | gripper (solid) and cube (dashed) paths of every motion over the start image; white = reference |
| `summary.json` | per motion: frames, duration, start/end errors vs the reference, render time, track visibility; APD |
| `gen_report.json` | sampler: filter pass counts, chosen samples, jerk / penetration medians |
| `labels.json` | B6 label check vs ManiSkill on the reference: tracks on part (strict, 1 px), flow vs zero flow |
| `scene.json` | the rebuilt world's render quality over the whole reference episode (PSNR / SSIM / LPIPS) |

Not in git (~0.2-0.45 GB per episode): the 4D bundles (`<motion>.4d.npz`: rgb, depth, part labels, optical and scene
flow, 3D/2D tracks with visibility) and the rebuilt world (`scene.splats.pt`); on Amogh's laptop in
`data/chtc/gen4d_runs/` and on CHTC in `gen4d_runs/`.
