# Progress

Shared log of what is built, by whom, and what is left. Task IDs follow `TASKS.md` (the detailed board that
`CLAUDE.md` refers to); `TASKS_helper.md` IDs are in brackets where they differ.

**Before starting work:** `git pull`, read this file, and add/claim your row (`in progress` + your name) so nobody
duplicates it. **When you finish:** set the status, list what exists, and paste the acceptance numbers.

Status: todo · in progress · done · blocked

## Task status

| Task | Owner | Status | What exists | Notes / numbers |
|---|---|---|---|---|
| S0.1 Repo scaffold [S1] | Amogh (Shivam's task) | done on Windows (2026-11-11); Linux = CI | `pyproject.toml`, `src/gaussbridge/__init__.py`, `tests/conftest.py`, `.gitattributes`, `.github/workflows/tests.yml`, README quick start | `pip install -e ".[dev]"` keeps the installed torch; see S0.1 below |
| S0.2 Laptops [S1] | each | in progress | Amogh: Windows done for B work (2026-11-10), see "Windows setup" | Macs can't run the planner natively (see Findings); use the CPU image below. Windows can't run the planner either (no mplib) |
| S0.3 Docker + CHTC [S2] | Aditya | done (CPU 2026-11-21, GPU 2026-12-03); NVIDIA Vulkan depends on the node | `docker/Dockerfile.cpu` (`bejuzb0/gaussbridge-cpu:0.2`), `docker/Dockerfile.gpu` (`bejuzb0/gaussbridge:0.2`, gsplat precompiled), `chtc/` (run.sh, gen_shard.sh, gen_demos.sub + list, interactive.sub, gpu_check.sh/.sub) | CPU jobs 60/60; GPU: CUDA + gsplat work, NVIDIA Vulkan missing on 2 of 3 GPU nodes → ManiSkill renders with lavapipe there; see S0.3 below |
| A1 Randomised planner | Aditya | done (2026-11-06) | `src/gaussbridge/sim/planner_gen.py`, `scripts/gen_demos.py`, `scripts/plot_refs.py`, `tests/test_planner_gen.py` | 80% / 100% success per attempt; see A1 below |
| A2 Extraction to Episodes | Aditya | done (2026-11-12) | `src/gaussbridge/sim/extract.py`, `scripts/extract_episodes.py`, `tests/test_extract.py` | 24/24 dev demos: one grasp interval, finger 18.3 mm; see A2 below |
| A3 Physics replay [A2] | Aditya | done (2026-11-13) | `src/gaussbridge/sim/replay.py`, `scripts/replay_episodes.py` | 40/40 succeed after round trip, end error ≤ 5.6 mm (bound 1 cm); see A3 below |
| A4 Full datasets | Aditya | done (2026-11-21) | release `data-a4-v1`, `data_stats/*.json`, `scripts/dataset_stats.py` | 24,096 episodes, all splits within 1% of plan, replay 20/20 per task; see A4 below |
| A5 DP baseline [S0.3] | Aditya | done (2026-12-05) | `chtc/dp_train.{sh,sub,txt}`, image `bejuzb0/gaussbridge:0.3` | PickCube, `pd_ee_delta_pos`, canonical demos: R-N = 2/5/40/80% at N = 10/25/50/100; see A5 below |
| A6 DP exporter | Aditya | done (2026-12-07; gs arm run in A7) | `export/maniskill_h5.py`, `scripts/export_dp.py`, `tests/test_export.py`, `chtc/dp_mix.{sub,txt}` | re-simulated ee-delta export: R-10/R-25 + 100 exported canonical demos = 81/83% (≈ R-100 80%); + 100 varied = 31/44%; see A6 below |
| A7 Downstream [A5, A6, C9] | Aditya | in progress (2026-12-08): control arms done; motion model, 25 real demos, seed 1: 83% (simulator images) / 58% (Gaussian images) vs planner 88% / 75%; other seeds running | `chtc/dp_a7.txt`, `chtc/dp_gs.txt`, `chtc/dp_mix.sub` (`list=`, `render=`, `assets=`) | Gaussian images: R-10/R-25 + P-100 = 73/79% (vs 81/83% ManiSkill images); + P-300 = 98/96%; see A7 below |
| B1 Capture environments | Amogh | done (2026-11-11) | `src/gaussbridge/sim/envs.py`, `src/gaussbridge/sim/capture.py`, `geometry.backproject`, `tests/test_capture.py`, `scripts/check_lighting.py`, `results/lighting/` | reprojection agreement 99.94–99.96%; lighting confirmed (21 dB cap); see B1 below |
| B2 Asset-mode captures | Amogh | done (2026-11-11) | `sim/capture.py` (`random_configs`, `apply_config`, `capture_configs`, `view_valid`, save/load), `scripts/capture_assets.py`, `tests/test_configs.py`, `results/b2/` | every visual robot link in ≥ 67 training views (need 20); see B2 below |
| B3 PartSplats + composition | Amogh | done (2026-11-12) | `src/gaussbridge/gs/{splats,raster,render}.py`, `geometry.viewmat_to_campos`, `tests/test_splats.py`, `scripts/check_splats_capture.py`, `results/b3/` | dense rasteriser vs gsplat 2.3e-6; part+camera rotation invariance 2e-5; lit colour model built; see B3 below |
| B4 Articulated reconstruction | Amogh | done (2026-12-06): models + acceptance (PR #11); floater fix (`amogh/b4-floaters`), variant prune + opacity reset | `gs/recon.py`, `gs/background.py`, `scripts/train_recon.py`, `chtc/recon.{sub,sh,txt}`, `tests/test_recon.py` | after floater fix: base 30.8 / 32.2 dB, 0 floater px; rings 27.9 / 28.2 dB; see B4 below |
| B5 Renderer for trajectories | Amogh | done (2026-12-06): renderer + 20-episode evaluation on CHTC (`amogh/b4-floaters`) | `gs/render.py` (`load_scene`, `episode_part_T`, `camera_viewmats`, `render_episode`), `recon.scene_info`, `sim/capture.py` (`make_policy_env`, `sim_render_episode`), `scripts/eval_render.py`, `chtc/eval_render.{sub,sh,txt}`, `tests/test_render_episode.py` | 20 test episodes: PickCube base 29.2 dB / SSIM 0.934 / LPIPS 0.039; StackCube base 28.3 dB, hand 25.1 dB; 15–19 ms per frame (A100); see B5 below |
| B7 Scene-mode reconstruction | Amogh | done (2026-12-08): 40 CHTC jobs; 2 snapshots + robot asset = asset-model quality (base 29.2 / 28.2 dB, hand 25.4) | `scripts/scene_mode.py`, `recon.reconstruct(..., fixed=)` (+ `freeze_grads`, masked `reset_opacities`), `sim/capture.py` (`episode_configs`, `sim_render_episode(segmentation=True)`), `eval/render_metrics.py`, `chtc/scene_mode.{sub,sh,txt}`, tests in `test_recon.py`, `test_capture.py` | see B7 below; `results/b7/` |
| B6 Labels: flow + tracks; 4D generation chain | Amogh | done (2026-12-08): 6 test episodes on CHTC, start + end -> 8 generated 4D trajectories each (`amogh/b6-4d-generation`) | `gs/render.py` (`render_episode(flow=)`, `orbit_cameras`, `track_points`, `episode_tracks`), `scripts/render_4d.py`, `scripts/eval_labels.py`, `chtc/gen4d.{sub,sh,txt}`, tests in `test_render_episode.py` | see "B6 + 4D generation" below |
| B8 | Amogh | todo | — | |
| C1 Geometry + trajectory core | Aditya (Shivam's task) | done (2026-11-06) | `src/gaussbridge/geometry.py`, `src/gaussbridge/trajectory.py`, `tests/test_geometry.py`, `tests/test_trajectory.py`, `tests/test_sim_integration.py` | 24/24 planner demos replay after the 128-step round trip; see C1 below |
| C2 Kinematics (PandaFK) [none] | Amogh (Shivam's task) | done (2026-11-11) | `src/gaussbridge/sim/kinematics.py`, `tests/test_kinematics.py` | link poses vs sim ≤ 9.1e-7 m on 50 random configs, both robots; see C2 below |
| C3 Dataset + model | Shivam | done (2026-11-14, PR #10) | `src/gaussbridge/model/{dataset,encoders,dit,flow,evaluate}.py`, `scripts/overfit_motion.py`, `scripts/check_memory.py`, `chtc/{overfit,check_memory}.{sub,sh}`, `tests/test_motion_*.py` | overfit on 10 real episodes: 6 mm / 0.9° / 0.026 rad to the nearest episode, endpoints exact; bf16 batch 256 = 26.8 GB; see C3 below |
| C5 Metrics + harness | Shivam | done (2026-11-14, PR #10); replay metric = A6's re-simulation | `src/gaussbridge/eval/{metrics,baselines}.py`, `scripts/eval_motion.py`, `tests/test_eval_metrics.py`, `results/c5/` | refs vs themselves: coverage 1, precision 1, minADE 0; penetration from C6; see C5 below |
| C4 Training pipeline | Shivam | done (2026-12-08): final StackCube + PickCube models (QK-norm, lr 1e-4, 50k steps; branch `shivam/c4-full-training`) | `src/gaussbridge/model/train.py`, `scripts/train_motion.py`, `configs/train/{stackcube,pickcube}_v1.yaml`, `chtc/{train.sub,train.sh,pack.sh}`, `tests/test_motion_train.py` | val (50k, object goal): StackCube minADE 1.62 cm / cov 0.99 / jerk 119; PickCube 1.76 / 0.97 / 177 (no fix E: jerk 2382); weights in `/staging/s/smittal39/gb/runs/`; see C4 below |
| C6 Guidance, projection, filters | Shivam | parts 1–3 done (PR #15); part 4 code done (2026-12-07, branch `shivam/c4-full-training`): filters, selection, `scripts/sample.py`; acceptance needs the full-data model | `src/gaussbridge/guidance/{collision,attach,guide,select}.py`, `scripts/{sweep_guidance,sample}.py`, `chtc/sample.{sub,sh}` | λ = 1: penetration −35% vs λ = 0, diversity unchanged; selection = medoid for DP data (A6), farthest-point for metrics |
| C7 Baselines | Shivam | partial (2026-12-08): straight line + forward-only in the C8 table; AR baseline todo | `eval/baselines.py`, `scripts/eval_motion.py` | see C8 below |
| C8 Metrics table | Shivam | first full table (2026-12-08), λ sweep + ablations todo | `chtc/eval_motion.{sub,sh}`, `results/c8/` | test split: model minADE 1.49 (Stack) / 1.68 cm (Pick), cov@3cm 0.99 / 0.96 vs straight 7.1 / 8.2 cm, 0; see C8 below |
| C9 Generated data for downstream | Shivam | PickCube set done (2026-12-08) | `scripts/sample.py`, `chtc/sample.{sub,sh}`, `/staging/s/smittal39/gb/gen/gen_pick_v2.tar` | 298 canonical starts × 4 = 1,192 motions, acceptance 60%, every start kept 4; see C9 below |

## A1 — randomised planner demos

**Run (any machine with Docker; on Apple Silicon this runs under emulation):**
```bash
docker build --platform linux/amd64 -f docker/Dockerfile.cpu -t gaussbridge-cpu:0.2 .
docker run --rm --platform linux/amd64 -v "$PWD":/work -w /work gaussbridge-cpu:0.2 pytest -q tests/test_planner_gen.py
docker run --rm --platform linux/amd64 -v "$PWD":/work -w /work gaussbridge-cpu:0.2 \
  python scripts/gen_demos.py --env-id StackCube-v1 --seed-start 0 --num-seeds 3 --refs-per-seed 4 --out data/raw/StackCube-v1/dev
```
Output per shard: `<out>.h5` + `<out>.json` (ManiSkill format, successful episodes only, no observations) and
`<out>.knobs.json` = `{episode_id: {seed, ref_idx, attempt, knobs, num_steps}}`.

Diversity plot: `python scripts/plot_refs.py data/raw/StackCube-v1/dev StackCube-v1 0 refs.png` (inside the image).

**Tests** (`tests/test_planner_gen.py`, 3 tests, ~7 s): knob sampling is reproducible and in range; for both tasks,
2 refs of one seed are saved, share the exact same start state, and have different actions.

**Acceptance (3 seeds × 4 refs, seeds 0–2):**

| Task | Success per attempt | Saved | Length (steps @20 Hz) | Refs differ |
|---|---|---|---|---|
| StackCube-v1 | 12/15 = **0.80** | 12/12 | 134–214, mean 165 | yes (plot) |
| PickCube-v1 | 12/12 = **1.00** | 12/12 | 113–213, mean 157 | yes (plot) |

* StackCube is exactly at the 0.8 bar on a small sample; recheck on a full shard in A4. All 3 failures were seed 2
  with grasp rotation 270°: the grasp is reachable but a later move fails; the retry fixes it.
* PickCube's shortest demo (113) is below the 120-step lower bound; that bound fits StackCube, and PickCube is a
  shorter task (no place, no release).
* Re-running the same shard gives identical files, including RRT demos.

**Decisions made (not settled by CLAUDE.md):**
* A failed attempt = any planner move returns -1, the planner raises, or the task is not solved at the last step.
  Failed attempts are discarded; after 3 failed attempts a reference is skipped (seed keeps fewer refs).
* Grasp yaw fallback: sampled k first, then k+1, k+2, k+3 (mod 4), first one the planner can reach (`dry_run`).
* Via waypoint = midpoint of lift pose and final target + the sampled offset; gripper orientation kept.
* When `rrt_transport` is set, RRTConnect is used for every transport move (via, pre-place, final place), each
  falling back to screw motion if RRT fails to plan. The planner has no table/cube obstacles in either mode.
* PickCube ignores `place_h` (recorded as 0 in the knobs file).

## C1 — geometry + trajectory core

**What's there** (all torch, any leading batch dims, differentiable; `Episode` stores numpy):
* `geometry.py`: `quat_to_matrix`, `matrix_to_quat` (returns w ≥ 0), `quat_mul`, `matrix_to_rot6d`,
  `rot6d_to_matrix`, `slerp`, `cube_symmetries` (24), `pose7_to_matrix`, `matrix_to_pose7`, `se3_inverse`,
  `transform_gaussians`, `sapien_pose_to_viewmat` (hand camera from `camera_link`), `look_at_viewmat`, `fov_to_K`,
  `project`.
* `trajectory.py`: `Episode` (fields of CLAUDE.md §6.2, `.actions()`, `.save()/.load()` npz), `resample`,
  `episode_to_motion` → `{x [128,4,10], ent_mask [4], log_dur}`, `known_mask(ent_mask, goal="full"|"objects"|"none")`,
  `decode_motion` (differentiable, for guidance), `motion_to_episode`.

**Tests** (`pytest -q tests/` in the CPU image: 10 tests, ~15 s; the first two files need only torch):
* `test_geometry.py`: rotation/pose round trips incl. 180° turns and noisy 6D; cube group is 24 elements and closed;
  moving Gaussians rotates their covariance as R Σ Rᵀ.
* `test_trajectory.py`: resampling keeps endpoints exactly, follows a rotation whose quaternion flips sign midway,
  and keeps the gripper command a clean ±1 step at the right time.
* `test_sim_integration.py` (uses ManiSkill + A1): camera helpers reproduce ManiSkill's base/hand extrinsics and
  intrinsics (1e-5) and project cube centres onto the cubes' segmentation pixels; a fresh planner demo (both tasks)
  → Episode → npz → 128-step motion → Episode keeps length and endpoints and still solves the task in physics.

**Round trip on all 24 A1 dev demos** (Episode → motion → Episode → replay `pd_joint_pos` + 10 hold steps):
| Task | Replay success | Max joint path error | Max object end error |
|---|---|---|---|
| StackCube-v1 | 12/12 | 0.0015 rad | 3.9 mm |
| PickCube-v1 | 12/12 | 0.0014 rad | 5.6 mm |

PickCube's end error is mostly not from resampling: replaying measured qpos as targets (the §6.2 action definition)
already gives up to 3.3 mm vs 0.7–2.0 mm with the planner's own actions. A3's bound is now 1 cm (see A3).

**Decisions made:**
* Gripper / attached are resampled by nearest sample (keeps endpoints exact); recorded in CLAUDE.md §6.3.
* The robot token stores finger joint 1 only; decoding sets both fingers to it.
* `matrix_to_quat` returns w ≥ 0 but ManiSkill quaternions can have w < 0: compare rotations, never raw quaternions.
* Duration stats `LOG_DUR_MU = log 8`, `LOG_DUR_SIGMA = 0.35` are placeholders in `trajectory.py` until A4.
* Pixel j covers u ∈ [j, j+1) (principal point W/2, H/2): index images with `floor(uv)`. Added to CLAUDE.md §4.

**For the next tasks:** A3 can lift the replay loop from `tests/test_sim_integration.py`.

## C3 — dataset + motion model (Shivam)

**Code** (`src/gaussbridge/model/`, all pure torch, run anywhere):
* `dataset.py` — `MotionDataset(episodes)`: per sample the clean grid `x0 [128,4,10]`, `known [128,4]`, the given copy
  `x_known` (endpoint noise 5 mm / 2° / 0.01 rad on the given copy only), `log_dur` normalised with `duration_stats`
  of the training episodes, cube shape points `[3,512,6]` (`box_shape_points`, same format as
  `PartSplats.shape_points`). Goal mode per sample: none 0.1 / objects 0.3 / full 0.6.
* `encoders.py` — `PointSetEncoder` (PointNet). No height-map encoder (constant input in v1, CLAUDE.md §6.4).
* `dit.py` — `MotionDiT`: 513 tokens (128 steps × 4 slots + duration), 8 blocks, d 384, adaLN-Zero, padded slots masked;
  30.5 M parameters; predicts 0 at initialisation.
* `flow.py` — `flow_loss` (logit-normal τ, given cells never noised, loss over free real cells, duration weight 0.1) and
  `sample` (40 Euler steps, given cells re-imposed every step). Padded slots and the robot spacer feature are held at 0.
* `evaluate.py` — `motion_errors`: joint rad, finger mm, object mm / deg, duration s.
* `trajectory.decode_motion` / `motion_to_episode` take `dur_stats` (the model's training stats) for generated motions.

**Tests:** 30 in `tests/test_motion_{dataset,dit,flow,evaluate}.py` (CPU, ~20 s): sample layout, goal-mode masks and
frequencies, noise sizes, padding isolation, every input reaches the output, batch independence, all parameters get
gradients, oracle tests (an oracle velocity gives zero loss and the sampler following it lands exactly on the data),
exact endpoints in all goal modes, a tiny model learning two motions. Every test was checked against a planted bug.
Two real bugs found this way: a noisy robot spacer feature (train/sample mismatch) and `known_mask` ignoring the device.

**Overfit check** (`scripts/overfit_motion.py`, CHTC job 8539260, A100 MIG 3g.40gb, 10k steps, batch 64, lr 3e-4
constant, full-goal mode, no endpoint noise; 10 StackCube dev episodes = seeds 0–2; 115 min):

| step | loss | joint (rad) | cube pos (mm) own / nearest | cube rot (deg) | duration (s) own / nearest | endpoints |
|---|---|---|---|---|---|---|
| 0 (untrained) | ~1.4 | ~2.0 | ~485 | ~125 | | |
| 1,000 | 0.172 | 0.050 | 13.9 / 11.8 | 1.89 | 0.53 | exact |
| 5,000 | 0.014 | 0.032 | 8.8 / 5.7 | 1.11 | 0.43 | exact |
| 10,000 | 0.011 | 0.036 / **0.026** | 10.5 / **6.0** | **0.97** / 0.93 | 0.57 / **0.04** | **exact (max diff 0)** |

"Nearest" = against the closest of the 10 training episodes. 5 of 10 samples reproduce their own episode (≈ 6 mm,
duration within 0.03–0.09 s); the other 5 reproduce a sibling with the **same start, same grasp yaw and end states
within 0.023 rad / 7 mm** (smaller than the endpoint noise), i.e. the same request with two valid answers. So the model
learned both modes; this is the diversity we want, not a failure. Loss plateaus at ≈ 0.011 (not → 0) with this simple
recipe (constant lr, no EMA); C4 candidates: lr decay + EMA, and rescaling joint features (arm joints vary with std
0.06–0.13 in model units vs noise std 1). Results: `runs/overfit_8539260/` locally, `~/gaussbridge/overfit/` on CHTC.

**CHTC lessons** (CLAUDE.md §3.5): Blackwell GPUs fail with torch 2.5.1 → request capability 8.0–9.0; job scripts
always return logs; one folder per job type under `~/gaussbridge/`.

## C3–C5 open items (branch `shivam/c3-c4-c5-model-training-eval`, one PR for all three)

Updated as results come in. The PR merges when every **merge blocker** is ticked; the rest stays open in its task.

| # | Task | Item | Merge blocker? | Status / evidence |
|---|---|---|---|---|
| 1 | all | CI green on Linux (planner + simulator tests, which cannot run on a Mac; shared files changed: `trajectory.py`, `kinematics.py`, `CLAUDE.md`) | yes | **done**: PR #10 CI run 43496909955, 86 passed, 5 skipped (GPU), 3m38s |
| 2 | C3 | Batch 256 in bf16 fits a 40 GB GPU (TASKS.md C3 acceptance) | yes | **done**: CHTC 8547380 on A100-SXM4-40GB: bf16 batch 256 peak **26.8 GB** (< 40 GB), 0.31 s/step; fp32 does not fit (OOM). 150k steps ≈ 13 h on this card (plan said 6–8 h) |
| 3 | C4 | GPU trial: full model, bf16, `pytorch_kinematics` install on the node, at least one real CHTC pause → restart → resume, validation metrics, `final_ema.pt` | yes | **done**: CHTC 8549894 (8547386 crashed first: macOS tar's hidden `._*.npz` files; fixed in `chtc/pack.sh` + `trajectory.episode_files`). Full model, bf16, A100; **two real pause → restart → resume cycles** (2143 → 2755 → 3000, exit 85, 85, 0); validation incl. C5 metrics on the node; `final_ema.pt` written. Details: C4 section |
| 4 | C3 | Overfit PickCube (1 object, padded slots on real data) | no (extra check) | **done** (CHTC 8547379.0, 10k steps): joint 0.024 rad, obj 8.4 mm (nearest ref 4.0), rot 0.9°, dur 0.36 s, endpoints exact; padded slots handled |
| 5 | C3 | Overfit StackCube with all goal modes; object-only evaluation on real data | no (extra check) | **done**: CHTC 8547379.1, 10k steps, trained on all goal modes: full goal 8.0 mm / 0.67° / 0.024 rad (nearest 3.9 mm); **object-only goal 9.7 mm / 0.68° (nearest 3.9 mm)**, joints 0.050 rad (robot end is free, so its joints may legitimately differ); endpoints exact in both modes |
| 6 | C3 | Overfit StackCube, full goal (TASKS.md C3 acceptance) | yes | **done**: CHTC 8539260, 6 mm / 0.9° / 0.026 rad to nearest episode, endpoints exact |
| 7 | C3 | Sampled endpoints equal the conditioning exactly (TASKS.md C3 acceptance) | yes | **done**: tests + every evaluation of 8539260 (max diff 0) |
| 8 | C5 | Sanity on dev data: references vs themselves coverage 1, precision 1, minADE 0; straight-line baseline scored | yes | **done**: `results/c5/*_dev.md` |
| 9 | C5 | Penetration metric (needs C6 sphere proxies) | no → C6 | todo |
| 10 | C5 | Physics-replay success (needs A3) | no → after A3 | todo |
| 11 | C5 | Decide the coverage threshold (3 cm is lenient: references differ by 1.7–2.9 cm) | no → C8 | open question |
| 12 | C4 | Real training run on the A4 split (150k steps) + val curves + 16 samples visualised (TASKS.md C4 acceptance) | no → after A4 | todo (needs A4) |
| 13 | C4 | Try joint-feature rescaling / check joint error plateau (≈0.03 rad in the overfit) | no → C4 follow-up | open question |

## C4 — training pipeline (Shivam)

```bash
python scripts/train_motion.py configs/train/stackcube_v1.yaml --run runs/<name> [--set optim.steps=1000 ...] [--max-minutes 120]
bash chtc/pack.sh <train episodes dir> <val episodes dir> <bundle dir>    # then condor_submit chtc/train.sub
```
* Recipe (CLAUDE.md §8.2) in `model/train.py::Trainer`: all goal modes + endpoint noise, AdamW 2e-4 / wd 0.01, 2k warm-up +
  cosine, grad clip 1.0, bf16 on GPU, EMA 0.999 (validation and `final_ema.pt` use it), checkpoints every 2k steps
  (atomic, last 2 kept). Validation: EMA loss over the val set; every 10k steps 16 samples per val start (object-only
  goal) scored with the C5 metrics (also coverage/precision @1 cm).
* **Exact resume:** all randomness of step n comes from a generator seeded by (seed, n); test: 5 steps + stop + new
  Trainer + resume == 12 uninterrupted steps, bit-identical weights/EMA/optimiser on CPU.
* **CHTC:** `chtc/train.sub` uses self-checkpointing: `--max-minutes` → checkpoint + exit 85 → HTCondor saves the run
  directory and restarts the job (maybe elsewhere, `+is_resumable`), which resumes. Public PyTorch image +
  `pip install pytorch_kinematics==0.7.6` + the two Panda URDFs shipped in the bundle (`GB_URDF_DIR`, kinematics.py).
* Config: plain YAML + strict overrides (decision, CLAUDE.md §1); floats in YAML need a dot (2.0e-4), overrides accept 1e-4.
* Bugs found by the tests: initial weights were unseeded (runs not reproducible), PyYAML read `1e-3` as text, a log
  window was dropped on pause, a second `--set` replaced the first.

**GPU trial (CHTC 8549894, 2026-11-13; StackCube dev, train = val = 12 episodes, 3000 steps, 12-min segments):**
| step | train loss | lr | val loss (EMA) | val samples (object goal, EMA): minADE / cov@3cm / prec@3cm / APD | jerk (m²/s⁶) |
|---|---|---|---|---|---|
| 1000 | 0.024 | 1.6e-4 | 0.875 | 41.4 cm / 0.00 / 0.00 / 46.2 cm | 4.2e7 |
| 2000 | 0.017 | 5.2e-5 | 0.136 | 8.6 cm / 0.00 / 0.00 / 8.8 cm | 2.8e6 |
| 3000 | 0.014 | 2e-7 | 0.049 | 2.9 cm / 0.58 / 0.29 / 3.5 cm | 3.6e5 |
Endpoints exact throughout. Findings for the real run: (1) samples are jittery: jerk 3.6e5 vs 2–8 for planner motions
(the C6 "jerk > 99th percentile of training" filter would reject everything); recheck after full training, else
smooth / more sampling steps. (2) Speed depends on the card: ~180 steps/min (segment 1) vs ~50 (segment 2).
(3) Checkpoints are 488 MB (model + EMA + optimiser): ~1 GB per run; write runs to /staging (home quota 40 GB).
Results: `/staging/s/smittal39/gaussbridge/trial_stackcube_dev.tar.gz`.

### Full-data training (2026-12-07, CHTC cluster 9320263, branch `shivam/c4-full-training`)
* Task **PickCube** (downstream task since A5), release `data-a4-v1` (7,986 train / 400 val episodes, fetched by the
  job over https), 100k steps (3,200 epochs; ~9 h on an A100), all goal modes, endpoint noise, EMA.
* Jitter fixes in the recipe (C6 "Jitter fixes tested"): **A** = 30% uniform τ (`loss.p_uniform`), and new **E** =
  per-feature standardisation (`model.feature_norm`): the flow runs on (x − mean) / std per (slot, feature) of the
  training motions (std floored at 0.05), stats stored in the model's buffers; inputs/outputs stay in the motion
  format, endpoints exact (tests: oracle zero loss and exact landing in the standardised space).
* Runs: `pick_v1_norm` (A + E) and `pick_v1_nonorm` (A only: safety run and the E ablation). Their val losses are
  in different spaces and not comparable; compare the val sample metrics (jerk, coverage, minADE).

**Result of the first full-data runs (2026-12-08): good until ~50k steps, then diverged.** Val samples every 10k
(object goal, EMA, 20 val starts × 16 samples):

| run | best step | minADE / cov@3cm / prec@3cm / APD / jerk at best | at 100k |
|---|---|---|---|
| PickCube A+E (9320263.0) | 30k | 1.77 cm / 0.96 / 0.90 / 3.6 cm / **236** | 3.21 cm / 0.36 / 0.24 / 4.9 cm / 7.2e5 |
| StackCube A+E (9320287.0) | 50k | 1.61 cm / 0.99 / 0.98 / 2.8 cm / **175** | 2.96 cm / 0.61 / 0.48 / 4.3 cm / 2.1e5 |
| PickCube A only (9320263.1, cancelled at 86k) | — | 10k: 2.74 cm / 0.73 / 0.51 / 4.8 cm / 2.5e4 (A+E at 10k: 4.9e3) | diverged too |

Cause: **gradient explosion**, not resuming (pauses at 40k/80k) and not fix E (the A-only run diverged as well).
Gradient norms (before clipping) jump from ~0.3 to 1e6–1e12 from ~45k (PickCube) / ~54k (StackCube), the training
loss doubles and never recovers. Only the last two checkpoints were kept, so the good 30–50k models are lost.
Fix (runs of 2026-12-08): **QK-norm** (LayerNorm of attention queries and keys per head, `model.qk_norm`), lr 1e-4,
50k steps, and every 10k-th checkpoint kept (`log.keep_every`) to choose the best by val samples.
Fix E looked right while it lasted: at 10k the A+E PickCube run had 5× lower jerk and better coverage than A only.

### Full-data training v2 (2026-12-08, CHTC 9321445 / 9322799): stable, final models
Recipe = v1 + QK-norm, lr 1e-4, 50k steps, keep every 10k-th checkpoint, 30-minute checkpoint segments
(`chtc/train.sub`; a backfill eviction with 120-minute segments lost 11k steps twice). No divergence in any run;
gradient norms stay < 1. ~3 h per run on one GPU. Val samples (object goal, EMA, 20 val starts × 16 samples):

| run | 10k | 20k | 30k | 40k | 50k (final) |
|---|---|---|---|---|---|
| StackCube A+E `stack_v2`: minADE cm / cov@3cm / jerk | 1.75 / 0.99 / 280 | 1.69 / 0.98 / 161 | 1.65 / 0.98 / 141 | 1.63 / 0.99 / 125 | **1.62 / 0.99 / 119** |
| PickCube A+E `pick_v2` | 1.91 / 0.94 / 454 | 1.81 / 0.97 / 240 | 1.77 / 0.97 / 179 | 1.76 / 0.97 / 176 | **1.76 / 0.97 / 177** |
| PickCube A only `pick_v2_nonorm` (fix-E ablation) | — | — | 2.03 / 0.96 / 2648 | 1.94 / 0.96 / 2481 | 1.94 / 0.97 / 2382 |

The final (50k) EMA model is the best or tied in every run, so `final_ema.pt` is used everywhere.
**Fix E is worth 13× in jerk** (177 vs 2382 at 50k) with better minADE/precision.
Weights: `/staging/s/smittal39/gb/runs/{stack_v2,pick_v2,pick_v2_nonorm}.tar.gz` on the CHTC submit node (2.8 GB each:
`final_ema.pt`, `ckpt/ckpt_00{1..5}0000.pt`, `config.yaml`, `log.jsonl`); readable by asdixit3 and akumar323 (ACL).

## C8 — test-split motion metrics (2026-12-08, first full table)
`chtc/eval_motion.sub`, test split of `data-a4-v1` (100 starts × 16 refs), S = 32 samples per case, guided/filtered
use λ = 1. Full tables (both goal modes, all columns): `results/c8/{stack_v2,pick_v2,pick_v2_nonorm}_test.md`.
Object goal (robot end unknown, the downstream setting); end object error is 0 for every inpainted method:

| task | method | end TCP (cm) | minADE (cm) | cov@3cm | prec@3cm | cov@1cm | APD (cm) | jerk | pen>5mm | accept |
|---|---|---|---|---|---|---|---|---|---|---|
| StackCube | refs | 0.56 | 0.00 | 1.00 | 1.00 | 1.00 | 2.71 | 3.7 | 0.00 | — |
| StackCube | straight | 18.34 | 7.09 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.93 | — |
| StackCube | **model** | 0.80 | **1.49** | **0.99** | 0.98 | 0.09 | 2.88 | 104 | 0.02 | 1.00 |
| StackCube | guided (λ=1) | 0.80 | 1.49 | 0.99 | 0.98 | 0.09 | 2.88 | 415 | 0.01 | 1.00 |
| StackCube | filtered | 0.69 | 1.39 | 0.98 | 0.98 | 0.21 | 2.50 | 729 | 0.00 | 0.68 |
| StackCube | forward-only | 0.97 | 1.53 | 0.99 | 0.98 | 0.07 | 2.95 | 106 | 0.02 | 1.00 |
| PickCube | refs | 0.39 | 0.00 | 1.00 | 1.00 | 1.00 | 3.51 | 3.3 | 0.00 | — |
| PickCube | straight | 12.23 | 8.17 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0.17 | — |
| PickCube | **model** | 0.99 | **1.68** | **0.96** | 0.96 | 0.09 | 3.50 | 163 | 0.00 | 1.00 |
| PickCube | guided (λ=1) | 0.92 | 1.68 | 0.96 | 0.96 | 0.09 | 3.50 | 1060 | 0.00 | 1.00 |
| PickCube | filtered | 0.70 | 1.66 | 0.95 | 0.97 | 0.14 | 3.22 | 2210 | 0.00 | 0.64 |
| PickCube | forward-only | 15.41 | 2.58 | 0.78 | 0.45 | 0.00 | 4.83 | 155 | 0.00 | 1.00 |
| PickCube | model, no fix E | 2.71 | 1.84 | 0.95 | 0.94 | 0.01 | 3.67 | 2460 | 0.23 | 1.00 |

Readings:
* The model beats the straight line everywhere (minADE 1.5–1.7 vs 7–8 cm, coverage 0.96–0.99 vs 0) and lands on
  the object end exactly; forward-only misses the end (StackCube object end 0.63 cm; PickCube it drifts 15 cm at the
  TCP and its precision drops to 0.45, i.e. the goal matters most on PickCube where the goal site is random).
* **Collision guidance at λ = 1 is not worth it:** penetration > 5 mm is already ≤ 2% without it, and it raises jerk
  4–6×. The filtered row inherits that (it filters guided samples), plus the projection's snap of the object to the
  TCP. Generation for C9 uses λ = 0. A λ sweep for the table is still open.
* Coverage@1cm stays low (≤ 0.2): samples are near references but not on them at 1 cm; @3cm is the headline (§10.1).

**Filter bug fixed (commit d12b9ab):** the joint-limit filter rejected ~94% of samples because the finger, fully
open (+1) for most of a motion, overshoots by ≤ 0.03 (0.6 mm). It is now clamped into [−1, 1]; arm joints are still
checked strictly. StackCube test (30 starts × 32): acceptance 4% → 74% (λ = 0), every start keeps samples;
the remaining rejections are the grasp projection (75% pass). λ = 0.25 adds 1 point of acceptance at 2× the time.

## C9 — generated PickCube data for A7 (2026-12-08, CHTC 9323541)
`chtc/sample.sub` with `pick_v2/final_ema.pt` on `PickCube-v1_episodes_policy_canon_new.tar` (release data-a6-v1,
canonical policy seeds 31000–31299, 298 files): object goal, S = 32 samples per start, λ = 0, filters on (grasp
projection, penetration ≤ 5 mm, joint limits; jerk filter off), **medoid** selection (A6: one consistent strategy per
start helps DP most), keep 4 → `gen_pick_v2/<seed>_<rank>.npz` (rank 00 = most typical) + `report.json`.
* 298 starts, 9,536 samples, 315 s on one GPU; acceptance 59.7% (projection 59.8%, penetration 99.8%, joint limits
  99.7%); no start without picks → 1,192 Episodes.
* Location: `/staging/s/smittal39/gb/gen/gen_pick_v2.tar` (10.9 MB, readable by asdixit3 and akumar323). For R-N +
  G-M with M = 300 take rank 00 of every start (`*_00.npz`, 298 motions); ranks 01–03 give more.
* Not yet: physics-replay success (A6's re-simulation filter reports it when exporting).

## C5 — metrics + evaluation harness (Shivam)

* `eval/metrics.py`: tracks = TCP (FK) + object centres on the 128-step grid; `ade`, `min_ade`, `coverage`, `precision`
  (@3 cm), `apd`, `mean_squared_jerk` (float64), `endpoint_errors` (object cm, object rotation with the 24 cube
  symmetries, TCP cm). Not yet: penetration (needs C6 sphere proxies), physics replay (needs A3).
* `eval/baselines.py`: `straight_line` (§8.4) in grid form; with an unknown robot end the robot stays at its start.
* `scripts/eval_motion.py --episodes <dir> --out results/c5/<name>`: cases = start seeds, goal modes objects + full
  (conditioning = reference 0), methods `refs` (sanity) and `straight`; a model plugs in as one more method.
* Tests (`tests/test_eval_metrics.py`, 8): hand-made tracks with known answers, jerk of t³ = 36, cube symmetry, TCP
  track = FK, baseline masks/half-way/valid rotations, harness sanity; each checked against a planted bug.

**Dev data (3 seeds × 4 refs per task, `results/c5/*_dev.md`), goal = objects:**
| task | method | end obj (cm) | end TCP (cm) | minADE (cm) | coverage@3cm | precision@3cm | APD (cm) | jerk (m²/s⁶) |
|---|---|---|---|---|---|---|---|---|
| StackCube | refs | 0.23 | 0.54 | 0.00 | 1.00 | 1.00 | 1.74 | 3.34 |
| StackCube | straight | 0.00 | 14.05 | 5.27 | 0.00 | 0.00 | 0.00 | 0.00 |
| PickCube | refs | 0.30 | 0.31 | 0.00 | 1.00 | 1.00 | 2.92 | 3.78 |
| PickCube | straight | 0.00 | 12.05 | 7.14 | 0.00 | 0.00 | 0.00 | 0.00 |

**Open question for C8 (threshold):** references from one start differ by only 1.7–2.9 cm ADE on average, below
the 3 cm coverage threshold of §10.1, so one sample can "cover" several references; with the full goal even the
straight line reaches coverage 0.17–0.33. Proposal: also report coverage/precision at 1 cm (and decide in C8).
Jerk alone does not separate the straight line (0) from real motion; coverage and precision do.

## C6 — guidance, projection, filters (Shivam, branch `shivam/c6-guidance-projection-filters`)

* Part 1 `guidance/collision.py`: robot links = 32 spheres per link fitted to the volume of the URDF collision
  geometry (`scripts/fit_spheres.py`, `guidance/spheres/*.json`), cubes = exact boxes, table z = 0. Measures EXCESS
  penetration over the pair's start/end value. Planner refs (dev, both tasks): max excess 2.5 mm (< 5 mm threshold).
* Part 2 `guidance/attach.py`: attachment energy + hard grasp projection (grip read 2 steps after grasping). All 24
  dev refs accepted; release error ≤ 7.9 mm StackCube (cubeA nudged by cubeB while placed), < 0.02 mm PickCube.
* Part 3 `guidance/guide.py` + `flow.sample(guidance=, guide_scale=)`: for τ < 0.6, Polyak step on x̂₀ = x_τ − τv,
  one per energy term (λ = 1 halves a violation, 2 removes it to first order; λ = 0 = unguided bit for bit); never
  moves given cells or attached flags. Tests on planner motions: cube 1 cm in the table → < 1 mm after one λ = 2
  step; 3 mm hand jitter → 40× lower attachment energy in 3 steps; slow 2 cm drift only halves (left to projection).
* **λ sweep, 2026-11-13 (CHTC 8581708, `scripts/sweep_guidance.py`, C3 overfit models, dev 3 seeds × 16 samples):**

| model / goal | λ | pen (mm) | pen > 5 mm | slip (mm/step) | proj ok | jerk | minADE (cm) | cov@1cm | APD (cm) | s/sample |
|---|---|---|---|---|---|---|---|---|---|---|
| StackCube / objects | 0 | 19.9 | 0.98 | 12.1 | 0.08 | 1.7e4 | 0.99 | 0.58 | 1.75 | 0.10 |
| | 0.5 | 15.1 | 0.92 | 9.4 | 0.19 | 1.2e4 | 0.95 | 0.67 | 1.70 | 0.20 |
| | 1 | 13.2 | 0.81 | 8.3 | 0.12 | 1.0e4 | 0.92 | 0.67 | 1.68 | 0.20 |
| | 2 | 11.0 | 0.71 | 11.3 | 0.10 | 1.7e4 | 0.92 | 0.58 | 1.77 | 0.20 |
| StackCube / full | 0 | 23.1 | 1.00 | 11.6 | 0.08 | 1.8e4 | 1.16 | 0.42 | 1.72 | 0.09 |
| | 1 | 14.9 | 0.92 | 8.6 | 0.12 | 1.2e4 | 1.11 | 0.50 | 1.68 | 0.20 |
| PickCube / full | 0 | 13.6 | 0.88 | 12.3 | 0.00 | 4.0e4 | 2.64 | 0.00 | 1.80 | 0.03 |
| | 1 | 9.3 | 0.79 | 8.5 | 0.00 | 2.3e4 | 2.60 | 0.00 | 1.67 | 0.07 |

  (full tables incl. λ = 0.25 and coverage@3cm (1.00 StackCube, 0.58 PickCube, unchanged by λ): on CHTC
  `~/gaussbridge/sweep/sweep_{stack,pick}/`.) Reading: guidance works in the right direction (penetration −35%,
  slip −30%, jerk −40% at λ = 1) at no cost in diversity or coverage, 2× sampling time. λ = 2 overshoots (slip and
  jerk rise again): **λ = 1 is the provisional choice.** But the samples themselves are far from physical (mean max
  penetration 1–2 cm, cube slipping ~1 cm per step in the hand, jerk 1e4 vs 2–8 for refs), so guidance cannot rescue
  them and the projection accepts only ~10%. The model's jitter is the bottleneck (C4 finding 1), not guidance.
  Re-run the sweep (and the C6 acceptance: 50 val pairs) on the C4 model trained on full data.

### Jitter diagnosis (2026-11-14, CHTC 8591071, `scripts/diagnose_jitter.py`, StackCube dev, full goal)

hf = RMS of |x_n − (x_{n−1} + x_{n+1})/2| (the part of a track its neighbours do not explain). Planner refs:
TCP 0.52 mm, objects 0.34 mm, joints 1.75 mrad, jerk 8.7.

| model | sampler 20 / 40 / 100 / 200 steps: hf TCP (mm) | bf16 vs fp32 (40 steps) | one-step guess from a noised REAL motion, τ = 0.02 / 0.1 / 0.3 / 0.6: hf TCP (mm) |
|---|---|---|---|
| C3 overfit, 10k steps, no EMA | 10.9 / 10.6 / 32.4 / 36.2 | 10.6 / 10.6 | 19.4 / 13.2 / 23.7 / 45.6 |
| C4 trial 3k steps, raw | 11.6 / 19.3 / 39.1 / 45.5 | 19.3 / 19.2 | 22.2 / 11.7 / 20.4 / 39.9 |
| C4 trial 3k steps, EMA | 54.4 / 65.7 / 82.5 / 88.8 | 65.7 / 65.6 | 39.1 / 45.2 / 58.9 / 71.8 |

Findings:
1. **Not precision** (bf16 = fp32 to 0.1%). **Not Euler error:** more sampling steps make it WORSE (×3 from 40 to
   200), the opposite of integration error.
2. **The network is worst at the lowest noise.** From a real motion noised to τ = 0.02 (barely any noise), the
   network's clean guess is jittery by 19–22 mm, worse than from τ = 0.1 (12–13 mm). The logit-normal τ (§8.2)
   almost never trains τ < 0.05 (logit(0.02) = −3.9σ), so the final sampling steps run where the network is
   untrained; more steps = more time there = more jitter. Fix candidates: mix uniform τ into the logit-normal
   (low τ gets trained), and/or end sampling with one jump x̂₀ from τ ≈ 0.1.
3. **Even at its best the network's output is ~20× rougher than the data** (10 mm vs 0.5 mm): it predicts each of
   the 128 time tokens with independent error. Transformer motion models are known for this (MDM adds velocity
   losses); candidates: a velocity/acceleration loss on x̂₀, or temporal patches (one token per 4 steps).
4. The EMA at 3k steps is worse than the raw weights: decay 0.999 still averages in early weights at 3k steps.
   Expected; not informative before ~10k+ steps.

### Jitter fixes tested (2026-11-14, overfit CHTC 8595116 + diagnosis 8604302, StackCube dev, all goals, 10k steps)

hf TCP (mm; refs 0.52) of samples, and of one-step guesses from real motions noised to τ = 0.02:
| recipe | 40 steps | 100 steps | last jump from 0.05 / 0.1 / 0.2 | guess at τ = 0.02 | hf objects (mm, refs 0.34) | hf joints (mrad, refs 1.75) |
|---|---|---|---|---|---|---|
| baseline (`stack_allgoals`) | 10.6 | 32.4 | 10.9 / 14.3 / 22.8 | 19.4 | 1.39 | 27.4 |
| A: 30% uniform τ (`stack_uni`) | 9.8 | **9.4** | 9.7 / 12.0 / 17.1 | **7.0** | 1.37 | 23.0 |
| B: vel + acc loss (`stack_smooth`) | **8.9** | 31.1 | 8.4 / 9.2 / 23.6 | 21.4 | 1.34 | 22.6 |
| A + B (`stack_uni_smooth`) | 13.2 | 11.9 | 15.1 / 15.6 / 20.7 | 12.8 | 2.34 | 30.0 |
Endpoint/goal accuracy unchanged (obj 8.1–8.8 mm full goal, endpoints exact).

Findings:
1. **A (uniform τ) fixes the instability:** more sampling steps no longer hurt (100 steps 9.4 vs 32.4 mm) and the
   network is now good at low noise (7 vs 19 mm at τ = 0.02). Keep it. But it barely changes 40-step samples.
2. **B helps a little (−15%) and does not combine with A** (A + B is worse than either). Not adopted.
3. **C (last-step jump) does not help** for any model. Not adopted.
4. **Still ~20× rougher than the data, and the roughness is in the JOINTS:** objects are 4× the refs, joints 13–16×.
   The joint features are squeezed: normalised by the joint LIMITS (range ~5.8 rad), real motions use only a sliver,
   feature std 0.06–0.14 (joint 7: 0.45) vs 0.13–0.22 for object positions and 1.0 for the flow noise. A per-cell error
   of 0.01 is 29 mrad on a joint (≈ 15 mm at the TCP) but 3 mm on an object. Next fix to test (E): standardise every
   feature by its training-set mean/std inside the model (stored with the checkpoint, motion tensor format unchanged).
   Then D (one token per 4 steps) if still needed.

## A2 — extraction to Episodes

```bash
python scripts/extract_episodes.py --split train --out data/episodes/StackCube-v1 data/raw/StackCube-v1/shard_*.h5
```
Writes `<out>/<split>/<seed:05d>_<ref:02d>.npz` (one `Episode` each, `meta` incl. knobs and `git_commit`) and packs
them as `<out>/<split>.tar` (one file for CHTC staging). In code: `sim.extract.load_shard(prefix)` → `[Episode]`;
`attached_mask(...)` is the §5 rule (gripper commanded closed, finger < 39 mm, cube centre < 2 cm from the TCP via
`PandaFK.tcp_pose`) and can be reused on generated motions.

**Tests:** `test_extract.py` (both tasks, fresh 1 seed × 2 refs shard): the carried cube is attached on exactly one
contiguous interval, finger 17–21 mm inside it, StackCube releases cubeA (and never attaches cubeB), PickCube still
holds at the end, knobs sidecar matched by episode id. `test_sim_integration.py`'s round-trip test now extracts with
`load_shard`. Full suite in the CPU image: 38 passed, 4 skipped (GPU).

**All 24 A1 dev demos:**
| Task | One grasp interval | Finger while held | Cube centre to TCP while held | Held at last step |
|---|---|---|---|---|
| StackCube-v1 | 12/12 (cubeB never) | 18.3–20.6 mm, median 18.3 | ≤ 4.7 mm | no (released) |
| PickCube-v1 | 12/12 | 18.3–20.5 mm, median 18.3 | ≤ 4.4 mm | yes |
The first held step reads ≈ 20.5 mm (fingers still closing), then 18.3 mm. CLAUDE.md §5 said "1–3 mm" to the TCP;
updated to ≤ 5 mm.

## A3 — physics replay

```bash
python scripts/replay_episodes.py data/episodes/StackCube-v1/train/*.npz --n 20 [--round-trip]   # A4 acceptance
```
`sim.replay.replay(ep, env=None)` resets with `ep.meta["seed"]` (raises if that does not reproduce the episode's
start, > 1 mm), runs `ep.actions()` + 10 hold steps (`pd_joint_pos`, physx_cpu) and returns
`{"success", "obj_end_err" [K] m}`. Reuse one simulator with `make_env(env_id)`. Generated episodes need
`meta["env_id"]` and `meta["seed"]` (the start seed) to be replayable.

**Tests:** `test_sim_integration.py`'s round-trip test now replays with `replay()` and also checks that a demo cut
halfway is reported as a failure (so the check can fail).

**Acceptance** (5 seeds × 4 refs per task, seeds 0–4, round trip = Episode → 128-step motion → Episode):
| Task | Replay | Success | Max joint path error | Max object end error |
|---|---|---|---|---|
| StackCube-v1 | round trip | 20/20 | 0.0015 rad | 3.96 mm |
| StackCube-v1 | as recorded | 20/20 | — | 5.97 mm |
| PickCube-v1 | round trip | 20/20 | 0.0014 rad | 5.64 mm |
| PickCube-v1 | as recorded | 20/20 | — | 3.4 mm |
All pass with the object end-error bound at **1 cm** (decided 2026-11-13; TASKS.md said 5 mm). Even unmodified
recorded demos replay up to 6 mm off: replaying measured joint positions as targets (§6.2 actions) lets objects
settle a few mm differently, independent of the round trip, so 5 mm flagged good demos. Both tasks' success
tolerances are ≥ 25 mm, and 1 cm matches the §8.3 release-error rejection threshold.

## S0.3 — CHTC CPU jobs (planner data for A4)

* Image: **`bejuzb0/gaussbridge-cpu:0.2`** on Docker Hub (public: CHTC pulls `docker://` images without a login; it
  holds only open-source packages, our code ships with each job). 3.5 GB, built from `docker/Dockerfile.cpu`.
  Rebuild → push under a **new tag** (CHTC caches tags).
* `chtc/run.sh` (any job): unpacks `code.tar` (made with `git archive`, so `$GIT_COMMIT` = the exact commit, written
  into every Episode's meta), sets `PYTHONPATH`, `HOME` = scratch dir and lavapipe, runs the command, packs `./out`.
* `chtc/gen_shard.sh <task> <split> <seed_start> <num_seeds> <refs>`: A1 generation + A2 extraction for one shard.
* `chtc/gen_demos.sub` + `chtc/gen_demos.txt`: 60 jobs = every split of CLAUDE.md §6.1 for both tasks (50 seeds per
  job). Each returns `shards/<task>_<split>_<seed_start>.tar` (raw shard + Episodes, ≤ 30 MB) to the submit
  directory (`/home`; files < 1 GB need no `/staging`). `chtc/smoke.txt` = one 2-seed shard.
  `chtc/interactive.sub` = debugging session in the image (`condor_submit -i`).

**Run (from /home on an access point; off campus the UW VPN is needed, port 22 is closed otherwise):**
```bash
git clone https://github.com/msritian/4D-GuassBridge.git && cd 4D-GuassBridge
git archive -o chtc/code.tar HEAD && mkdir -p shards logs
condor_submit chtc/gen_demos.sub          # smoke test first: last line "... from chtc/smoke.txt"
condor_watch_q                            # CHTC asks for this instead of `watch condor_q`
```

**Verified on CHTC (ap2002, 2026-11-21):**
| Run | Cluster | Result | Wall time | Resources used (requested) |
|---|---|---|---|---|
| smoke, 2 seeds × 2 refs | 8921124 | 4/4 demos, exit 0 | 2 min submit → tar back (18 s executing) | CPU 0.86, memory 550 MB (4 GB), disk 17 MB (4 GB) |
| full, 60 jobs | 8921291 | 60/60 exit 0, no holds | ≈ 15 min (58 started within 1 min; the 800-demo test shards finish last) | — |
Requests lowered to 2 GB memory / 2 GB disk from the smoke numbers (CHTC: tune requests from the job log). The image
download does not count against `request_disk`.

## S0.3 — GPU image and GPU node check (2026-12-03)

* Image: **`bejuzb0/gaussbridge:0.2`** (public, 4.3 GB), `docker/Dockerfile.gpu`: torch 2.5.1 (CUDA 12.4),
  mani_skill 3.0.1, **gsplat 1.5.3 precompiled** for GPU capability 8.0/8.6/8.9/9.0, the ManiSkill v3.0.1 Diffusion
  Policy baseline at `/opt/ManiSkill/examples/baselines/diffusion_policy` (+ diffusers 0.31.0, tyro 0.9.2), NVIDIA
  Vulkan ICD files, and lavapipe. `0.1` (Nov 22) is the same without gsplat; use `0.2`.
* Two stages: gsplat is compiled in `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel` (has nvcc; no GPU needed with
  `TORCH_CUDA_ARCH_LIST`) and only the wheel is copied into the Debian trixie runtime (keeps Mesa 25 lavapipe, which
  SAPIEN accepts). Built on an M3 Mac under x86 emulation in **16 min** (gsplat compile 11 min, `MAX_JOBS=2` for
  Docker's 8 GB VM). Jobs load `gsplat.csrc` directly: no JIT compile on the node.
* `chtc/gpu_check.sub` (3 copies) + `chtc/gpu_check.sh`: nvidia-smi, torch CUDA, Vulkan devices + which NVIDIA
  graphics libraries the node mounted, gsplat render of 1k random Gaussians, ManiSkill StackCube rgb with
  `render_backend="gpu"` and `"sapien_cpu"`.

**Results on CHTC (ap2002):**
| Cluster | Node, GPU | torch CUDA | gsplat | NVIDIA Vulkan | ManiSkill rgb, 20 steps |
|---|---|---|---|---|---|
| 9011769 (image 0.1) | gpu4006, L40S | ✓ | — | ✗ (llvmpipe only) | `gpu`: crash "Failed to find a supported physical device cuda:0" |
| 9014195 (image 0.1) | sgomezgpu6000, RTX PRO 6000 Blackwell (cap. 12.0) | ✗ no sm_120 kernels in torch 2.5.1 | — | ✓ (graphics libs mounted) | `gpu`: crash (torch CUDA); `sapien_cpu`: 0.07 s on the NVIDIA GPU |
| 9159224 ×3 (image 0.2) | gpu5000, H200 | ✓ | ✓ precompiled, 1k Gaussians 256² in 0.5 s | ✗ (only `libnvidia-gpucomp` mounted) | `gpu`: crash; `sapien_cpu`: 2.2 s (lavapipe) |
Jobs used ≤ 1 GB memory; 15 s executing once the node has the image (104 s with the image download); 5–15 min wait
for a GPU.

**What this means**
* **Keep GPU jobs off Blackwell:** `gpus_maximum_capability = 9.0` (Shivam's `train.sub` already has it).
* **NVIDIA Vulkan depends on the node and we cannot fix it in the image:** on gpu4006 and gpu5000 the runtime mounts
  NVIDIA's compute libraries but not the graphics ones (`libGLX_nvidia`, `libnvidia-glcore`, `libnvidia-glvkspirv`).
  So S0.3 acceptance (b) "NVIDIA Vulkan works" holds only on some nodes. In GPU jobs, create ManiSkill envs with
  `render_backend="sapien_cpu"`: it uses NVIDIA Vulkan where mounted and lavapipe otherwise (ManiSkill's default
  `"gpu"` crashes whenever torch sees CUDA but Vulkan has no NVIDIA device).
* **Lavapipe cost:** ≈ 0.11 s per StackCube step (2 cameras, 128²) vs ≈ 3.5 ms with NVIDIA Vulkan. For A5 the
  Diffusion Policy training loop needs no rendering, but its periodic evaluation (100 episodes × ≤ 400 steps) would
  take ≈ 1 h each with lavapipe: evaluate less often during training, full evaluation at the end (or on CPU jobs).

## A7 — downstream control arms (in progress, 2026-12-08)

The arms of §10.3 that don't need generated motions (C9), run with the A6 setup: PickCube, `pd_ee_delta_pos`,
30k iterations, 100-episode evaluations every 5k, peak `success_once`, mean ± std over seeds 1–3. Added demos are
canonical planner demos from new start seeds, exported and re-simulated by `scripts/export_dp.py`.
Jobs: `chtc/dp_mix.sub list=chtc/dp_a7.txt` (cluster 9306246) and
`chtc/dp_mix.sub list=chtc/dp_gs.txt render=gs assets=dp_inputs/PickCube-v1_assets_gs.tar` (cluster 9319759,
Amogh's post-floater PickCube assets, 809,798 Gaussians). Run tars: `data/a7/runs/`.

| Arm | s1 | s2 | s3 | mean ± std |
|---|---|---|---|---|
| R-10 (A5) | 1% | 3% | 1% | 1.7 ± 1.2% |
| R-10 + P-100, ManiSkill images (A6) | 88% | 91% | 65% | 81.3 ± 14.2% |
| R-10 + P-100, **Gaussian images** | 75% | 70% | 74% | **73.0 ± 2.6%** |
| R-10 + P-300, ManiSkill images | 98% | 97% | 99% | **98.0 ± 1.0%** |
| R-25 (A5) | 5% | 5% | 4% | 4.7 ± 0.6% |
| R-25 + P-100, ManiSkill images (A6) | 88% | 90% | 71% | 83.0 ± 10.4% |
| R-25 + P-100, **Gaussian images** | 75% | 81% | 81% | **79.0 ± 3.5%** |
| R-25 + P-300, ManiSkill images | 96% | 96% | 97% | **96.3 ± 0.6%** |
| R-10 + SL-100 (straight line) | 2% | 1% | 1% | 1.3 ± 0.6% |
| R-25 + SL-100 (straight line) | 1% | 2% | 2% | 1.7 ± 0.6% |
| R-50 (A5) | 45% | 54% | 22% | 40.3 ± 16.5% |
| R-50 + P-100, ManiSkill images | 93% | 95% | 92% | **93.3 ± 1.5%** |
| R-50 + V-100 (varied), ManiSkill images | 53% | 63% | 42% | **52.7 ± 10.5%** |
| R-100 (A5, reference) | 81% | 84% | 74% | 79.7 ± 5.1% |

* **Gaussian images cost ~4–8 points, within seed noise.** Same motions and simulator states, only the rgb differs
  (B5 renderer): 73.0 vs 81.3% at N = 10, 79.0 vs 83.0% at N = 25. The Gaussian-image runs vary less across seeds.
  So the appearance gap is small; A7's sim-rendered control arm is optional, not needed to explain results.
* **More oracle demos keep helping:** 300 added demos reach 96–98%, above R-100 (80%). This is the ceiling a
  generated-motion arm (R-N + G-M) can approach.
* **Varied motions still help less at N = 50** (+12 points vs +53 for canonical), as in A6 at N = 10/25.
* Rendering inside the DP job worked on CHTC (`1/100 31000_00.npz: 82 -> 82 steps`, no errors); jobs took ~63 min.
* Figure: `results/a7/success_vs_n.png` (`scripts/plot_a7.py`, numbers copied from this table).
* **Straight-line arm (done, 2026-12-08, cluster 9321612): no help, as expected** (1.3 / 1.7% vs R-N 1.7 / 4.7%). R-10 / R-25 + 100 straight-line motions (SL-100) between
  the same starts and ends as P-100 (`scripts/make_straight.py`: full goal, joints linear, gripper closes half way, cube
  never carried; same duration), shipped as `dp_inputs/PickCube-v1_episodes_straight.tar`. They all fail the task
  (local check 0/5), so the exporter keeps them with `--keep-failed` (`KEEP_FAILED=1`, `keep_failed=1` in
  `dp_mix.sub`; the json marks them `success: false`). Expect ≤ R-N: bad motions must not help.
* **Gaussian images at N = 50 (partly done, cluster 9322616, `chtc/dp_gs50.txt`):** seed 1 = **89%** (vs 93% with
  ManiSkill images, same seed). Seeds 2–3 are **on hold** (`condor_hold`, 2026-12-08 20:12) so the motion-model runs go
  first; DP cannot resume, so they restart from scratch when released (`condor_release 9322616`).
* **Generated-motion arms (running, 2026-12-08):** C9's `gen_pick_v2` (Shivam: model `pick_v2`, object-only goal,
  32 samples per start, no collision guidance `--lam 0`, 4 kept per start by medoid; 1,192 motions over the 298 starts of
  `policy_canon_new`, 60% of samples accepted) copied to `dp_inputs/PickCube-v1_episodes_gen_pick_v2.tar`. Arm = the
  rank-0 motion (`*_00.npz`) of the first 100 starts, i.e. the same starts as P-100. Local check: 30/30 re-simulate
  successfully under `pd_ee_delta_pos`; 103–164 steps (planner demos 70–124). The exporter's physics filter is
  therefore the "filtered" arm too. ManiSkill images: `list=chtc/dp_gm_sim.txt` (cluster 9323631, tag G100sim);
  Gaussian images: `list=chtc/dp_gm_gs.txt render=gs assets=…` (cluster 9323632, tag G100gs).

### A7 — results with the motion model (2026-12-08; all 3 seeds 2026-12-09)

**What was tested.** Does adding motions made by our learned motion model (Shivam's `pick_v2`) help a robot policy
learn PickCube, compared with adding the same number of motions from the ManiSkill motion planner? Everything except
the source of the 100 added motions is identical: the same 25 real demos (planner demos at seeds 30000–30024), the
same 100 new start positions (seeds 31000–31099; the model only gets each start and the cube's goal, never the
planner's motion), the same Diffusion Policy training (30k iterations, training seed 1) and the same evaluation (100
episodes every 5k iterations, best score reported). Every added motion is replayed in the ManiSkill simulator first, so
the policy learns from physically valid states; 100 of 101 generated motions passed (start 31096 failed and was
replaced by 31100). "Images" says who drew the camera images the policy trains on: the ManiSkill simulator, or our
Gaussian-splat renderer (B5).

| Added to the 25 real demos | ManiSkill images | Our Gaussian renderer |
|---|---|---|
| nothing (baseline) | 5% | — |
| + 100 straight-line motions (bad motions: control) | 1% | — |
| + 100 varied planner demos (the kind of data the model was trained on) | 53% | not run |
| **+ 100 motions from the motion model** | **83%** | **58%** |
| + 100 planner demos in one consistent style (best case) | 88% | 75% |
| reference: 100 real demos, nothing added | 81% (mean 79.7%) | — |

**Readings (seed 1 only; seeds 2–3 queued):**
* **The generated motions help nearly as much as the planner's.** With the same simulator images: 83% vs 88%, up from
  5% with the real demos alone, and above the 53% of the varied planner data the model learned from. 25 real demos +
  100 generated motions also matches 100 real demos (81%).
* **Our Gaussian images cost more with the model's motions:** 83 → 58% (25 points) vs 88 → 75% (13 points) for the
  planner demos. Unexplained so far. A guess to check: the model grasps the cube ~22° off its faces, so the cube twists
  in the gripper, where Gaussian renders may differ most from the simulator. Could also be seed noise.
* The Gaussian-image run was still improving at the end of training (5 → 41 → 51 → 53 → 58 → 58%); the
  simulator-image run peaked at 15–20k iterations (0 → 4 → 56 → 77 → 83 → 81 → 70%).

**How the model's motions differ from the planner's** (same 100 starts, median [10th, 90th percentile]; script in the
session scratchpad, not committed): duration 6.8 s [5.9, 8.1] vs 4.7 s [4.2, 5.3]; gripper path 0.48 vs 0.42 m; lift
height 17 vs 15 cm; one gripper close in both (no chattering); grasp angle vs the cube's faces 22° [5°, 39°] vs 0°;
gripper jerk 123 vs 8 m²/s⁶ (the model's paths are shakier; the simulator's controller smooths part of it).

**Queue (2026-12-08 22:50):** the 10 remaining motion-model runs (10 real demos × seeds 1–3 and 25 real demos × seeds
2–3, both image sources), Gaussian-image runs first (`condor_prio`). About 70 min each, one at a time: last result
~tomorrow 09:30. Job outputs: `data/a7/runs/dp_canon_pick_G100{gs,sim}_pd_ee_delta_pos_R25_s1.tar`.

**Update 2026-12-09 01:10.** Marking the queued jobs resumable (`condor_qedit <cluster> is_resumable true`) let them use
backfill GPUs: 3 finished together and the last 6 now run at once (~02:30). New results (best eval, evals every 5k):
* 25 real demos, Gaussian images: seed 2 **74%** (1, 3, 54, 74, 64, 64, 62), seed 3 **51%** (0, 5, 33, 50, 51, 40, 42)
  → seeds 1–3 = 58 / 74 / 51% = **61.0 ± 11.8%** (consistent planner demos, same images: 79.0 ± 3.5%).
* 10 real demos, simulator images: seed 1 **81%** (0, 8, 81, 81, 80, 74, 78), vs 88% for consistent planner demos.
* 10 real demos, Gaussian images: seed 2 **54%** (0, 14, 44, 51, 54, 54, 37), seed 3 **39%** (1, 3, 18, 27, 29, 39, 31)
  → seeds 1–3 = 36 / 54 / 39% = **43.0 ± 9.6%** (consistent planner demos, same images: 73.0 ± 2.6%).
* 10 real demos, simulator images: seed 2 **84%** (2, 11, 80, 84, 84, 83, 71), seed 3 **81%** (0, 4, 71, 71, 81, 60, 76)
  → seeds 1–3 = 81 / 84 / 81% = **82.0 ± 1.7%** (consistent planner demos, same images: 81.3 ± 14.2%).
* 25 real demos, simulator images: seed 2 **90%** (0, 9, 78, 90, 87, 88, 90), seed 3 **73%** (0, 1, 38, 69, 73, 70, 66)
  → seeds 1–3 = 83 / 90 / 73% = **82.0 ± 8.5%** (consistent planner demos, same images: 83.0 ± 10.4%).

**All 3 seeds (2026-12-09 01:50), 100 added motions, mean ± std:**

| Added motions | Images | 10 real demos | 25 real demos |
|---|---|---|---|
| nothing | simulator | 1.7 ± 1.2% | 4.7 ± 0.6% |
| varied planner demos (the model's training data) | simulator | 31.0 ± 5.6% | 43.7 ± 13.6% |
| **motion model** | simulator | **82.0 ± 1.7%** | **82.0 ± 8.5%** |
| consistent planner demos | simulator | 81.3 ± 14.2% | 83.0 ± 10.4% |
| **motion model** | Gaussian | **43.0 ± 9.6%** | **61.0 ± 11.8%** |
| consistent planner demos | Gaussian | 73.0 ± 2.6% | 79.0 ± 3.5% |

Reading: with simulator images the generated motions are as good as the planner's demos (and match 100 real demos,
79.7%); with our Gaussian images they lose 30 / 18 points more than the planner's demos do. That extra loss is the
open question (cube twisting in the gripper at the model's ~22° grasp angle is the first thing to check).
* Re-simulation kept 100 of 101 generated motions in every run (start 31096 fails).
Full tables: `results/dp_runs.md`.

## A6 — DP exporter for generated demos (done, 2026-12-07)

**What:** `scripts/export_dp.py` turns Episodes (planner demos now, motion-model samples later) into a DP demo file:
`pd_ee_delta_pos` actions, observations in the env's own layout, rgb from our Gaussians (`--render gs`, B5's
`render_episode`) or ManiSkill (`--render sim`, `sim_render_episode`). `chtc/dp_train.sh` exports inside the DP job
(`GEN=<npz tar> GEN_M=M RENDER=…`) and merges the first N real demos + M exported ones (CLAUDE.md §9, as built).
Branch `aditya/a6-export` starts from Amogh's unmerged `amogh/b4-floaters` (B5 renderer).

**Labels must lead the motion.** The controller aims at *measured* TCP + action·0.1 m, and the PD arm lags its target
by ~1.5 steps. The step-to-step TCP displacement (lead 1) is 2.6× smaller than ManiSkill's own converted labels, and
replaying it open loop fails on every demo (arm too slow, gripper closes early). Open loop is the wrong test (errors
add up without feedback); closed loop, the way a policy acts (each step aims at the demo's TCP `lead` steps ahead of
where the arm is):

| lead (steps) | 1 | 2 | 2.5 | 3 | 4 |
|---|---|---|---|---|---|
| success (20 canonical PickCube demos) | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| mean TCP gap to the demo | 7.3 mm | 2.7 mm | **0.9 mm** | 2.3 mm | 6.8 mm |
| mean \|action\| (ManiSkill's labels: 0.050) | 0.021 | 0.043 | — | 0.064 | 0.085 |

Lead 2.5 (`maniskill_h5.LEAD`): **199/199** canonical demos (gap 0.9 mm, cube end error median 2.1 mm) and **100/100**
varied A4 train demos (ref 0 of seeds 0–99; gap 0.5 mm). Format: every key, shape and dtype equals ManiSkill's
converted PickCube file (minus `env_states`, which DP doesn't read); `tests/test_export.py` (CPU image) passes.

**New demos:** 298/300 canonical PickCube demos at seeds 31000–31299 (local Docker, 70–121 steps, mean 95):
`dp_inputs/PickCube-v1_episodes_policy_canon_new.tar` on the submit node (copy in `data/a6/`).
**Local smoke** (image 0.3, CPU): R-10 + 10 exported → in-job export 10/10 replay successes, merge, DP loads the
merged file and logs loss.

**Validation runs** (`chtc/dp_mix.sub`, 30k iterations, 100-episode evals every 5k, seeds 1–3, N ∈ {10, 25}):
R-N + P-100 sim (canonical planner, our export, ManiSkill images: is the exporter as good as ManiSkill's own
conversion? expect ≈ R-100 = 80%) and R-N + V-100 sim (varied planner demos: does motion diversity hurt DP?).
The gs arm (same motions, Gaussian images) waits for B4's post-floater PickCube assets.
Submitted 2026-12-06 as cluster 9289368, all 12 exit 0. **Results with the first, kinematic export (superseded by the
re-simulated export below)** (peak `success_once`, 100 episodes per eval):

| Arm | s1 | s2 | s3 | mean ± std |
|---|---|---|---|---|
| R-10 (A5) | 1% | 3% | 1% | 1.7 ± 1.2% |
| R-10 + P-100 sim (canonical, our export) | 53% | 47% | 45% | **48.3 ± 4.2%** |
| R-10 + V-100 sim (varied, our export) | 5% | 3% | 3% | **3.7 ± 1.2%** |
| R-25 (A5) | 5% | 5% | 4% | 4.7 ± 0.6% |
| R-25 + P-100 sim | 75% | 66% | 53% | **64.7 ± 11.1%** |
| R-25 + V-100 sim | 9% | 12% | 8% | **9.7 ± 2.1%** |
| R-100 (A5, reference) | 81% | 84% | 74% | 79.7 ± 5.1% |

Every in-job replay check: 100/100. Exported canonical demos help a lot (R-10: 2% → 48%, R-25: 5% → 65%) but stay
below the same number of real demos (R-100 ≈ 80% with fewer demos in total); varied motions barely help
(one motion style per start is what DP at small N needs; matters for C9's sample selection).

**Gap ablation** (cluster 9289994, `chtc/dp_gap.sub`, 15 jobs): R-10 + the same kind of 100 extra canonical demos
(seeds 31000–31099) converted by ManiSkill, with our exporter's fields swapped in one at a time
(`scripts/swap_dp.py` computes them from the converted file's own states): none | labels | qvel | grasp | all three.
On those states (10 demos): our labels ≈ ManiSkill's (corr 0.997, mean |diff| 0.005 vs mean |a| 0.050); our qvel
(central differences, which see the next state) is 19% larger than the simulator's (corr 0.982); the grasp flag
differs on 0.9% of steps. "none" vs our export = the whole gap; "all three" vs our export = what the motion itself
(joint-position planner run vs ManiSkill's ee re-simulation) adds.
Results (peak `success_once`; seeds 1–2, seed 3 cancelled: two seeds are enough for a diagnosis the re-simulated
export already acted on; all 10 runs in release `data-a6-v1`):

| Fields swapped in | s1 | s2 | mean |
|---|---|---|---|
| none (ManiSkill's conversion) | 93% | 90% | **91.5%** |
| labels | 82% | 84% | 83.0% |
| qvel | 88% | 91% | 89.5% |
| grasp | 90% | 86% | 88.0% |
| all three | 82% | 84% | **83.0%** |
| our kinematic export (P-100, R-10) | 53% | 47% | **50.0%** |

The fields together cost ~9 points (mostly the labels; qvel and grasp are within noise); the other ~33 come from the
**states themselves**: our export keeps the planner's joint-position run, ManiSkill re-simulates the demo under ee control,
so its states (joint configurations, TCP orientation drift under a position-only controller, contacts) are the ones
the policy meets in evaluation. Fix to try: export by closed-loop re-simulation under `pd_ee_delta_pos` (the
`--check` loop), recording the simulated states and the actions actually applied, then render those states.

**Re-simulated export (2026-12-06, `maniskill_h5.resimulate`, replaces the kinematic export):** 5 canonical demos
(seeds 31000–31004) vs ManiSkill's conversion of the same seeds: same lengths, qpos within 0.014 rad, TCP 1.0 mm,
actions within ~6% (mean |diff| 0.003 vs |a| 0.05), grasp flag identical. `tests/test_export.py` passes; local DP
smoke passes. Validation rerun with it: `chtc/dp_mix.sub` (tags P100rs, V100rs), cluster 9290523, all 12 exit 0
(2026-12-06/07; outputs `dp_runs/dp_canon_pick_{P,V}100rs_*`, copies in `data/a6/runs/`). Published with the new
demos and the gap-ablation runs as GitHub release **`data-a6-v1`** (`gh release download data-a6-v1 -p 'PickCube-v1_*'`).

**Final A6 result** (peak `success_once` over 7 evals 0–30k, 100 episodes each; mean ± std over seeds 1–3):

| Arm | s1 | s2 | s3 | re-simulated export | kinematic export |
|---|---|---|---|---|---|
| R-10 (A5) | 1% | 3% | 1% | 1.7 ± 1.2% | |
| R-10 + P-100 sim (canonical) | 88% | 91% | 65% | **81.3 ± 14.2%** | 48.3 ± 4.2% |
| R-10 + V-100 sim (varied) | 37% | 30% | 26% | **31.0 ± 5.6%** | 3.7 ± 1.2% |
| R-25 (A5) | 5% | 5% | 4% | 4.7 ± 0.6% | |
| R-25 + P-100 sim (canonical) | 88% | 90% | 71% | **83.0 ± 10.4%** | 64.7 ± 11.1% |
| R-25 + V-100 sim (varied) | 53% | 50% | 28% | **43.7 ± 13.6%** | 9.7 ± 2.1% |
| R-100 (A5, reference) | 81% | 84% | 74% | 79.7 ± 5.1% | |

* **The exporter is right:** 100 exported canonical demos added to 10 or 25 real ones reach R-100 (≈ 80%); the
  re-simulation closes the ~30-point gap of the kinematic export. Every exported motion re-simulated successfully.
* **Varied motions help, much less:** +29 points at N = 10 and +39 at N = 25 vs +80 / +78 for canonical. More real
  (canonical) demos let DP use varied ones better. For C9: select generated motions close to one consistent strategy
  per start (not maximum diversity), and mix with real demos.
* Seed 3 is the weakest seed in 3 of 4 arms (65, 26, 71, 28%): expect ±10 points per run.
* Not done: the gs arm (Gaussian images of the same re-simulated states) waits for B4's post-floater PickCube assets
  (`scene.splats.pt`, `background.pt`, `scene.json`); `RENDER=gs ASSETS=<tar>` in `dp_mix.sub`.

## A5 — Diffusion Policy baseline (done, 2026-12-05)

**Job** (`chtc/dp_train.sub`, one GPU job per line of `chtc/dp_train.txt`: N ∈ {10, 25, 50} × seeds {1, 2, 3},
100k iterations): download `StackCube-v1_raw_policy_real.tar` from release `data-a4-v1` (HTCondor https input) → merge
the two shards in seed order → `replay_trajectory --use-env-states -o rgb --count N` (the demo JSON's
`render_backend="sapien_cpu"` carries over) → patched `train_rgbd.py` → `dp_runs/dp_R<N>_s<seed>.tar` (TensorBoard,
best checkpoints, `gpu_mem.csv` sampled every 60 s). The outlier `30076_00` (1,802 steps) is never used: seeds
30000–30049 hold 49 demos, so N = 50 stops at 30050.

**ManiSkill v3.0.1's DP does not train `pd_joint_pos` as shipped** (CLAUDE.md §5 assumed it did). `dp_train.sh` patches
a copy of `train_rgbd.py` (each replacement asserted to match exactly once):
* dataset: `NotImplementedError` for non-delta control modes → pad after a trajectory with its last action (absolute
  targets: arm and gripper hold still; the code's own NOTE suggests this);
* agent: asserts action space = [−1, 1] because DDPM clips samples there; our arm targets are radians → actions mapped
  to [−1, 1] by the action-space bounds (= joint limits; gripper already [−1, 1]) in `compute_loss`, mapped back in
  `get_action`;
* eval envs: `render_backend="sapien_cpu"` (S0.3).
* `evaluate()` reads the vector env's `info["final_info"]`, which gymnasium 1.x removed (`KeyError` with 1.4.0) →
  image **`0.3`** pins `gymnasium==0.29.1` (ManiSkill 3.0.1's minimum; no pip conflicts).

**Local smoke** (image 0.2 + gymnasium 0.29.1, M3 Mac, x86 emulation, CPU): 2 demos replayed 2/2, 20 iterations,
3 evaluations of 2 episodes, output tar written.

**CHTC smoke** (job 9159641, image 0.3, `chtc/dp_smoke.txt`: N = 10, 2k iterations; gpu4006 L40S, no NVIDIA Vulkan
→ lavapipe): replay 10/10 in ≈ 2 min; training ≈ 21 it/s (loss 0.038 at 2k); one 100-episode evaluation (400 steps,
10 envs on 12 CPUs) = **11.5 min**, success 0 at iteration 0 as expected; GPU memory 5.9 GB, host memory 13 GB
(request lowered to 24 GB). No final evaluation at 2k because DP only evaluates when `total_iters % eval_freq == 0`.
Estimate per full run: 100k iterations ≈ 80 min + 11 evaluations ≈ 2.1 h ≈ 3.5–4 h (< 12 h limit).

**First batch (cluster 9160017, joint-limit action scaling): every evaluation 0%** (`success_once` 0 in all of them;
N=10 seed 2 ran the full 100k: 11 × 0). Cancelled 13:50–14:20 (job .3 had also been evicted once, code 1013, and
restarted from 0: DP cannot resume). Second patch (scaling by training-data min/max, commit 79f822f), job 9160478
(ours, N=50, 100k): also 11 × 0.

**Why (2026-12-03 afternoon): pipeline is correct, the policies don't learn the whole task.**
* Code checks: eval env obs == demo obs at the demo seed (state and rgb difference 0.0); demo actions solve the task
  in the eval env; EMA weights copied before each eval; action-chunk indexing, padding, frame stacking as in training.
* Probe of saved checkpoints (`--save-freq`; open loop = predict on training frames, closed loop = one episode from
  that demo's seed, CPU in Docker):
| Checkpoint (20k iters, N=50) | open-loop error | closed loop |
|---|---|---|
| official ManiSkill demos, `pd_joint_pos` (E1, job 9161786.0) | 0.002–0.005 rad | grasps cube A at step 48, lifts 8–12 cm, carries it around, drops and re-grasps; never places on B |
| ours, `pd_joint_pos` (diag, job 9161048) | 0.002–0.010 rad | gets within 3–5 cm of cube A, never grasps; pushes it ~15 cm; gripper command oscillates |
* Ours vs official: joint-7 (wrist) range over the 50 training demos is −3.1…2.8 rad (4 grasp yaws, `grasp_yaw_k`)
  vs −1.15…−0.30 rad; our demos are also slower (median 172 vs ~100 steps) with random heights/via points/speeds.
  So each grasp mode has ~12 demos: the policy averages between modes near the cube.
* Diag eval videos (`data/a5/diag/…/videos/`, 10 per eval): the arm goes to the cubes and hovers over them.
* Control runs (cluster 9161786, `chtc/dp_check.sub`: N=50, seed 1, 30k iterations, 50-episode evals every 5k):
| | `pd_joint_pos` | `pd_ee_delta_pos` |
|---|---|---|
| official demos | E1: 0 at every eval (grasps, doesn't place) | E2: 0 until 20k; **4% at 25k** (2% at end), 2% at 30k |
| ours | diag (N=50 s4): 0 (doesn't grasp); 9160478 (100k): 0 | E3: 0, 0, **2% at 10k and 15k**, then 0 at 20k–30k |
  E2 = ManiSkill's own StackCube rgb setting: the pipeline can produce stacking policies, but 50 demos × 30k
  iterations is barely past the start of learning; ee-delta learned placing before joint control did.
  Verdict: only `pd_ee_delta_pos` ever stacks (both demo sources); joint control never does. Every rate is at the
  noise floor (2% = 1 of 50 episodes), so all four cells are under-trained: E2 vs E3 does not yet separate
  official from ours. Next: ee-delta, more demos/iterations, and a canonical-knob demo set to test diversity.
* Outputs in `data/a5/` (not in git): E1, E2, E3 and diag tars with checkpoints, fixed-run tar.
* Canonical policy demos (fix for the diversity problem): `gen_demos.py --canonical` = fixed knobs
  `planner_gen.CANONICAL` (grasp yaw k=0 with fallback, reach 5 cm, lift 10 cm, no via/pre-place, speed 0.9, screw
  only), split `policy_canon` (`chtc/gen_canon.txt`, seeds 30000–30199, cluster 9162668, ~2 min per shard):
  **193/200** saved, 82–134 steps (median 106; official ≈ 100), joint-7 range −1.79…0.50 rad (ours −3.1…2.8,
  official −1.15…−0.30). DP input = `dp_inputs/StackCube-v1_raw_policy_canon.tar` on the submit node (flat
  h5/json/knobs of the 4 shards; copy in `data/a5/canon/`), `DEMOS=canon` in `dp_train.sh`.
* Next check (cluster 9162686, `pd_ee_delta_pos`, evals every 5k, 50 episodes): canon N=50 30k (vs E3),
  canon N=100 100k, official N=100 100k (reference ceiling at that budget).
  * canon N=50 30k (9162686.0): 0, 0, 0, **2% at 15k**, then 0 → same as E3 (ours) and E2 (official) at this
    budget. Consistent demos alone don't fix N=50 × 30k; the limit is demos × iterations for every source.
  * canon N=100 100k (9162686.1, = ManiSkill's own StackCube rgb recipe in `baselines.sh` except max steps 400 vs
    200): 0 to 15k, then 2–8% (`success_once`, peak **8% at 55k**; mean 3.7% over 15k–100k; 0% at 100k). Learns
    a little but plateaus far below a usable baseline.
  * official N=100 100k (9162686.2): 0 to 5k, then 0–12% (peak **12% at 75k**, mean 4.8% over 15k–100k, 8% at
    100k). Pooled over the 18 evals from 15k (900 episodes): official 43 vs canon 33 successes — within noise.
  * **Conclusion:** at N=100, ManiSkill's own StackCube rgb recipe reaches only ~5% here, and our canonical demos
    match it. The ceiling is DP rgb × StackCube × 100 demos, not our demos. The planned R-N with N ∈ {10,25,50}
    would be ~0% for every arm → §10.3 needs more demos (curve over N), PickCube as primary, and/or more eval
    episodes. Still to rule out: our train_rgbd patches (an unpatched official run) and ManiSkill's reported number.
  * **ManiSkill3 paper (arXiv 2410.00425, Table III, checked in the PDF):** DP, RGB, StackCube-v1, 100 motion-planning
    demos = **0.61** best success during training (1000 demos 0.81; PickCube 100 demos 0.76; state obs: StackCube
    100 demos 0.90). Training iterations, eval episodes and control mode are not stated there; `baselines.sh` uses
    `pd_ee_delta_pos`, 100k iterations, max steps 200. Our best is 0.12 → a real gap in our setup.
  * Unpatched check (cluster 9213358, `condor_submit chtc/dp_check.sub patch=stock sfx=_stock`): official N=100,
    100k, ManiSkill's `train_rgbd.py` with only the render-backend patch (`PATCH=stock` in `dp_train.sh`). Result: peak
    10%, mean 4.6% over 15k–100k (patched: 12%, 4.8%) → **our patches are not the cause.** Also checked: ManiSkill's
    `main` DP code is identical to v3.0.1 (`train_rgbd.py` and `diffusion_policy/*`); training frames from both
    cameras look correct (lavapipe); the best patched checkpoint mostly hovers 3–10 cm from cube A (5/8 episodes),
    grasps in 3/8, lifts once, never places. Gap to the paper's 0.61 is outside the training code (env version,
    rendering, eval protocol). PickCube check (official demos, ManiSkill recipe N=100 30k, paper 0.76): cluster
    9239201, `condor_submit chtc/dp_check.sub task=PickCube-v1 patch=stock sfx=_pick`.
  * **PickCube (9239201): 0, 8, 60, 76, 84, 86, 86%** `success_once` at 0–30k (`success_at_end` up to 58%) vs the
    paper's 0.76 → our pipeline (sapien_cpu rendering, eval, conversion) reproduces ManiSkill's published PickCube
    result. StackCube at N=100 stays ≤ 12% in 4 runs (official ×2, canon, unpatched) vs the paper's 0.61, so the
    StackCube gap is task-specific (we cannot reproduce that number), not a pipeline bug.
  * Implication for §10.3: StackCube DP rgb at N ≤ 100 gives no usable baseline. PickCube does (86% at N=100), so
    a PickCube R-N curve (N = 10…100, canonical demos) has room for generated data to help. Team decision.
  * **Paper vs public code (2026-12-04): no setup difference; the paper's 0.61 is not what ManiSkill's own code gets.**
    The paper's appendix gives no DP settings beyond "motion planning demos, best success during training".
    `train_rgbd.py`, `baselines.sh` (StackCube rgb: `pd_ee_delta_pos`, 100k iters, max steps 200, `physx_cpu`) and
    `scripts/data_generation/replay_for_il_baselines.sh` (`--use-first-env-state -c pd_ee_delta_pos -o rgb`) are
    unchanged since the RGB baseline was added (PR #876, 2025-02-22) and match ours; StackCube env, `panda_wristcam`
    and the table scene have no behavioural changes since 2024-08. ManiSkill's public W&B benchmark run of exactly
    that command (wandb.ai/stonet2000/ManiSkill, run `oj2viw5q`, StackCube rgb 100 demos, 2025-02-23): `success_once`
    0 until 15k, then 1–8%, **peak 8%, final 6%** — the same as our 8–12%. Their PickCube rgb run (`2j97yoou`): 81%
    (ours 86%). Only one seed exists for each. **Decision (Aditya, 2026-12-04): A5/A7 downstream task = PickCube-v1.**
  * Is the 0.61 code anywhere? No. The IL tables first appear in the paper's v2 (2025-05-30; v1 of 2024-10 has none),
    after the released RGB DP (PR #876, 2025-02-22). The only other RGB DP code ever in the repo is its precursor
    (arnavg115's PR #643, merged into branch `dp-cleanup`, commit 109f50d), which defaulted to RGB+depth. W&B
    (`stonet2000`: projects ManiSkill, RLScaling, PPO-ManiSkill-GPU-SpeedRun, reverse-forward-rl-ms3) has only the 8%
    StackCube rgb run. The paper's other cells do match public runs (DP state StackCube 100: 0.90, 990: 0.99; ACT rgb
    StackCube 990: 0.80, PickCube 1000: 0.98; DP rgb PickCube 0.82 vs 0.76), so the StackCube rgb 0.61 comes from an
    unpublished run. Open PR #1083 (2025-05, unverified, maintainer asked if it was tested) shifts DP's action window
    by obs_horizon − 1; the current indexing is consistent with `get_action`, so that PR would misalign it.

* **PickCube R-N curve (main A5 baseline, 2026-12-04):** canonical PickCube demos (`chtc/gen_canon_pick.txt`, seeds
  30000–30199, cluster 9252268: 199/200 saved, 71–124 steps, mean 95; ~2 min per shard) packed flat as
  `dp_inputs/PickCube-v1_raw_policy_canon.tar`; `chtc/dp_train.sub` = N ∈ {10, 25, 50, 100} × seeds 1–3,
  `pd_ee_delta_pos`, 30k iterations (ManiSkill's PickCube recipe), 100-episode evals every 5k, 200-step episodes
  (`MAXSTEPS`, ≈ 2× mean demo). Outputs `dp_runs/dp_canon_pick_pd_ee_delta_pos_R<N>_s<seed>.tar`. Submitted
  2026-12-04 as cluster 9252311 (12 jobs, ~35 min each on a GPU; all exit 0). Copies in `data/a5/pick/`.
  **Result — PickCube R-N baseline (`success_once`, 100 episodes per eval, evals at 0, 5k, …, 30k):**

  | N | peak per seed (s1, s2, s3) | mean ± std of peak | at 30k (mean) | `success_at_end` peak (mean) |
  |---|---|---|---|---|
  | 10 | 1, 3, 1% | 1.7 ± 1.2% | 1.0% | 0.7% |
  | 25 | 5, 5, 4% | 4.7 ± 0.6% | 1.0% | 2.7% |
  | 50 | 45, 54, 22% | 40.3 ± 16.5% | 37.7% | 20.0% |
  | 100 | 81, 84, 74% | 79.7 ± 5.1% | 75.3% | 56.0% |

  N=100 matches ManiSkill's own demos (paper 0.76, their W&B run 0.82, our official-demo check 0.86), so the
  canonical planner demos are as learnable as ManiSkill's. The curve jumps between N=25 (≈5%) and N=100 (≈80%):
  R-10 / R-25 leave a wide margin for generated demos to show a gain in A7; N=50 has a large seed spread (22–54%).

Eval seeds: DP resets its eval envs without seeds, so they are random, not the 40000+ range of §6.1 (a clash with
the 100 training seeds is very unlikely). Checkpoints are saved only on a new best success rate.

## A4 — full datasets

**Where:** GitHub release **`data-a4-v1`** (public): `<task>_episodes_<split>.tar` (Episodes), `<task>_raw_<split>.tar`
(ManiSkill h5/json/knobs per shard, for `replay_trajectory --use-env-states`), `<task>_stats.json`, job logs,
`SHA256SUMS`. 1.6 GB in total. Not in git; no `/staging` copy (the team shares through the release).
```bash
gh release download data-a4-v1 -R msritian/4D-GuassBridge -p 'StackCube-v1_episodes_*' -p SHA256SUMS
```
Stats: `data_stats/<task>.json` (`python scripts/dataset_stats.py --episodes data/episodes/<task> --logs <job logs>
--out data_stats/<task>.json`): counts per split, planner success, lengths, train log-duration μ/σ, joint and
object ranges.

**Acceptance** (counts within 10% of plan; 20 random train episodes replay):
| Split (seeds × refs) | StackCube-v1 | PickCube-v1 |
|---|---|---|
| train (0–1499 / 0–999 × 8) | 11,925 / 12,000 | 7,986 / 8,000 |
| val (10000–10049 × 8) | 399 / 400 | 400 / 400 |
| test (20000–20099 × 16) | 1,588 / 1,600 | 1,599 / 1,600 |
| policy_real (30000–30099 × 1) | 99 / 100 | 100 / 100 |
| planner success per attempt | 14,011 / 15,297 = **0.92** | 10,085 / 10,523 = **0.96** |
| length median / p99 / max (steps) | 172 / 364 / 2,956 | 156 / 261 / 683 |
| train log-duration μ / σ | 2.168 / 0.249 | 2.061 / 0.225 |
| replay 20 random train episodes | **20/20**, end error ≤ 18.5 mm | **20/20**, ≤ 3.3 mm |
Every split within 1% of plan. StackCube's per-attempt success is 0.92 on the full run (A1's 0.80 was 15 attempts).

**Known outliers (kept, decided 2026-11-21; filter in training if they hurt):**
* **Wild joint paths:** total joint travel > 12 rad (median 5.5, p99 11.4): StackCube 123 episodes (0.9%), PickCube
  25 (0.25%); 88 of the StackCube ones are also > 400 steps. The arm moves the whole time (no idling): the planner
  takes a long way round. PickCube's are all RRT transports; StackCube's mostly screw moves. Longest: StackCube
  test `20009_06` (2,956 steps, 32.8 rad).
* **No grasp interval:** 9 StackCube episodes where cubeA is never `attached` by the §5 rule although the task
  succeeds (likely pushed rather than carried, e.g. train `00287_07`). All other episodes: exactly one interval.
* **Replay drift:** StackCube train `00288_07` (a normal 132-step demo) replays 18.5 mm off at the end, still a success.

## S0.1 — repo scaffold

* `pip install -e ".[dev]"` (extras: `gs` = gsplat + render metrics, `train` = hydra + wandb, `dev` = pytest/ruff).
  Install torch first from the right index (CLAUDE.md §3); the pins match, so pip leaves it alone (checked with
  `--dry-run` on the Windows CUDA env). No more `PYTHONPATH=src` needed (pytest also sets it).
* `tests/conftest.py` skips `test_planner_gen.py` / `test_sim_integration.py` where mplib is missing (Windows, Mac),
  instead of failing at import. Mark new tests `@pytest.mark.sim` (ManiSkill + Vulkan) or `gpu` (CUDA).
* CI (`.github/workflows/tests.yml`): every PR and push to main runs `pytest` in `python:3.11-slim-trixie` with
  lavapipe (same setup as `docker/Dockerfile.cpu`), so planner + sim tests run on Linux even when the author can't.
* `.gitattributes`: text stored with LF, so `chtc/*.sh` never get Windows line endings.

## C2 — Panda forward kinematics

`PandaFK(robot_uid="panda_wristcam" | "panda", device, dtype)`: `link_poses(qpos, base_pose=None, links=None)` →
`{link: T_world_link [..., 4, 4]}`, `tcp_pose(qpos)`, `hand_camera_viewmat(qpos)` (OpenCV world→camera, wristcam
only). `qpos [..., 9]` in ManiSkill order, any batch dims, differentiable; `base_pose` = pose7 or 4×4, default
`(-0.615, 0, 0)`. Reads ManiSkill's URDF without importing ManiSkill (no SAPIEN/Vulkan needed, e.g. in training jobs).

**Acceptance** (`tests/test_kinematics.py`, 50 random configs within joint limits, all 15 links, float64):

| Robot (task) | Max position error | Max rotation-matrix error | Hand-camera viewmat vs ManiSkill extrinsic |
|---|---|---|---|
| panda_wristcam (StackCube) | 8.6e-7 m | 1.3e-6 | 1.0e-6 |
| panda (PickCube) | 9.1e-7 m | 1.3e-6 | — |

Also tested: batch shapes `[2, 3, 9]`, base-pose shift, gradients w.r.t. joint angles. Speed: 26 ms for 4096
configs (all links, CPU). **A2** can use `tcp_pose` for the attached rule; **B1/B5** use `hand_camera_viewmat`.

## B1 — capture environments

* `import gaussbridge.sim.envs` registers `StackCubeCapture-v1` / `PickCubeCapture-v1` (task env + capture rings;
  `capture_rings=` kwarg to change them). Tables: `OBJECTS`, `POLICY_CAMERAS`, `DEFAULT_ROBOT`, `CAPTURE_ENV`.
  Default rings (`RINGS`): wide 36 cams (CLAUDE.md §7.2) + close 16 cams (r 0.5 m, ≈ 2.3 mm/px) + policy cameras
  = 54 cameras for StackCube, 53 for PickCube; 0.34 s / 0.21 s per capture (RTX 4060, `sapien_cpu`).
* `capture.part_table(env)` → `Part(name, kind, seg_id)` from `segmentation_id_map` (StackCube 19 parts, PickCube 18;
  PickCube's panda has finger pads and no camera links). `capture_state(env)` → dict per camera
  `{rgb uint8, depth float32 m, seg int16 part index (-1 none), viewmat, K}` (policy cameras first; ManiSkill itself
  lists `hand_camera` last) + `part_names, part_kinds, part_T, qpos`. `geometry.backproject` = inverse of `project`.
* Depth from the `minimal` shader is camera-z in whole millimetres (int16), so 1 mm quantisation.

**Acceptance** (`tests/test_capture.py`): points back-projected from one camera, carried with their part's pose and
projected into another camera land on their own part's pixels wherever visible (5 mm depth test):
| Check | Agreement (all parts) | Worst part |
|---|---|---|
| Same configuration, 60 random camera pairs | 99.94% | cubeA 98.3% (edges touching the table) |
| After moving the arm (±0.5 rad) and cubeA (lifted, yawed), 60 pairs | 99.96% | panda_link0 97.9% |
Hand camera viewmat from `PandaFK` = capture viewmat (< 1e-5). Tests assert > 99.5% overall and > 95% per part.

**Lighting check** (`python scripts/check_lighting.py --out results/lighting`): rotate a part and the camera together
(same part-frame geometry and view, mask IoU 1.0): cubeA pixels change up to 12/255 mean (21 dB), arm (joint 1) up to
16/255 (≈ 30 dB within ±60°, 21.5 dB at 150°). So the §7.3 part-frame SH colour model is capped near 21 dB on cubes
→ lighting-aware colour planned for B3/B4 (CLAUDE.md §7.3).

## B2 — asset-mode captures

```bash
python scripts/capture_assets.py --task StackCube-v1 --out data/assets/StackCube-v1/captures.pt     --sheet results/b2/StackCube-v1_sheet.png      # 8 train + 2 held-out configs, seed 0
```
Runs anywhere ManiSkill renders (laptop, CHTC CPU job with lavapipe, GPU job); output is **one file per task**
(fits the "few big files" staging rule) + `<out>.report.json`. Load with `capture.load_captures(path)`;
`capture.config_state(cap, r)` returns configuration r in the B1 `capture_state` format. Format: CLAUDE.md §7.2.

* `random_configs(task, n, seed)` (no simulator needed, FK only): CLAUDE.md §7.2 asset-mode distribution around the
  env's own start pose (`envs.HOME_QPOS`: joint 7 is −π/4 for `panda_wristcam`, +π/4 for `panda`).
* **Invalid views:** with ±0.6 rad noise the arm sometimes swings into a close-ring camera (eye inside a link, the
  frame is one flat grey surface). Each (configuration, camera) gets `valid`; false when one part fills ≥ 90% of the
  view with median depth < 10 cm. Reconstruction (B4) must skip them. Seed 0: StackCube 4/540, PickCube 2/530.

**Acceptance** (`results/b2/<task>.report.json`, contact sheets `results/b2/<task>_sheet.png`):
| Task | Cameras | Capture time (10 configs) | File | Weakest visual robot link (train views ≥ 50 px) | Objects |
|---|---|---|---|---|---|
| StackCube-v1 | 54 | 2.7 s | 197 MB | panda_leftfinger 71 (others 156–338) | cubeA 353, cubeB 364 |
| PickCube-v1 | 53 | 3.0 s | 196 MB | panda_leftfinger 67 (others 69–330) | cube 381 |
Tests: `tests/test_configs.py` (limits, link heights, clearances, resting/floating, determinism, `view_valid`);
`tests/test_capture.py::test_capture_configs_apply_reproject_and_roundtrip` (applied poses equal config + FK,
reprojection between two different configurations > 99.5%, save/load round trip). Full suite: 19 passed.

## B3 — PartSplats + composition

```bash
pytest -q tests/test_splats.py                       # 13 tests; the 2 gsplat comparisons need CUDA (marked gpu)
python scripts/check_splats_capture.py --captures data/assets/StackCube-v1/captures.pt --out results/b3
```
* `gs/splats.py` — `PartSplats` (an `nn.Module`): gsplat-style pre-activation params in `splats.params`
  (a `ParameterDict` that `DefaultStrategy` can densify directly; `part_id` is a non-trainable Parameter),
  `world(part_T [P,4,4])` (composition, differentiable in `part_T` for pose refinement), `colors(world, campos)`,
  `part_onehot(groups=None)`, `shape_points(name, n=512)` (shape-token input, §6.4), `subset`, `merge`, `save`/`load`,
  `part_T_from_dict`. `init_from_points(points, rgb, part_id, names, kinds, color_mode=..., part_T=...)` (§7.2 init,
  works on GPU). Two colour models: `"sh"` (§7.3 part-frame SH) and `"lit"` (world-lit albedo + normal + SH residual,
  matching SAPIEN's `minimal` shader; formula in CLAUDE.md §7.3).
* `gs/raster.py` — `rasterize(...)` → colours [C,H,W,D], expected depth, alpha, meta. `backend="gsplat"` (CUDA,
  `RGB+ED`, `packed=False`) or `"dense"`: a differentiable PyTorch copy of gsplat's classic kernels (Jacobian clamp,
  eps2d 0.3, 1/255 alpha threshold, exclusive 1e-4 transmittance stop, pixel centres at +0.5) for CPU tests.
* `gs/render.py` — `render(splats, part_T, viewmats, Ks, W, H, background, features)` (B5 extends it).
* **Fix in `geometry.matrix_to_quat`:** its backward was NaN at the identity rotation (`sqrt(0)`), which would have
  broken pose refinement and any gradient through part poses. Now takes the root only of positive entries (as
  pytorch3d); forward values unchanged, new test `test_matrix_to_quat_has_finite_gradients_at_identity`.

**Acceptance** (RTX 4060 laptop, gsplat 1.5.3 built from source):
| Check (TASKS.md B3) | Result |
|---|---|
| (1) identity poses vs plain gsplat with its own SH evaluation (degree 2, 300 Gaussians, 2 cameras) | max abs 2.7e-7 (rgb), 2.4e-7 (alpha) |
| (2) rotate part and camera together about the part origin, `"sh"` mode (dense, CPU) | identical to 2e-5 (rgb, alpha, depth) |
| (3) dense rasteriser vs gsplat, random 2-part scene, 3 cameras, background + 2 label channels | max abs 1.5e-6 rgb, 2.3e-6 labels/alpha, 1.8e-7 m depth (target 1e-3) |
Also tested: covariances transform as R Σ Rᵀ; `"lit"` matches the SAPIEN diffuse formula for one Gaussian and changes
under a part+camera rotation unless the lights rotate too; lit albedo init round trip; `part_id`, albedo and normals
survive gsplat's `duplicate`/`split`/`remove`; subset/merge/save/load. Full suite: 34 passed.

**Real-capture check** (`results/b3/<task>.splats_check.{json,png}`): back-project StackCube configuration 0
(all valid cameras, ≤ 20k points per part, opacity 0.9, no optimisation), pose with the **held-out** configurations'
part poses, render the policy cameras:
| View | Mask IoU | Part-label accuracy | PSNR (raw init) |
|---|---|---|---|
| base_camera, held-out cfg 8 / 9 | 0.772 / 0.774 (0.9998 without far ground) | 0.944 / 0.928 | 12.7 / 12.5 dB |
| hand_camera, held-out cfg 8 / 9 | 0.968 / 1.000 | 0.896 / 0.910 | 17.5 / 18.8 dB |
PickCube: same numbers within 0.01. Frames, FK-driven composition and the renderer agree with ManiSkill on real data.
Two findings for B4: (a) the far floor (> 3 m, dropped by §7.2's init rule) is 22–25% of every base_camera frame and
must be modelled; (b) blurry init Gaussians of `panda_hand` (sized for the far rings) bleed into the bottom of the
hand camera from ~3 cm away; label errors there are almost all `panda_hand`, which training on hand-camera views
should fix.

## B4 — articulated reconstruction

**Run:** `python scripts/train_recon.py --captures data/assets/<task>/captures.pt` (30k iterations; `--set key=value`
overrides any `ReconConfig` field). Writes `scene.splats.pt`, `background.pt`, `<object>.points.npy` and
`recon.json` next to the captures, and `results/b4/<task>.recon.{json,png}`.

**What exists**
* `gs/recon.py`: `reconstruct(cap, ReconConfig)` → (PartSplats, EnvMap, info). Init by back-projecting every training
  configuration into part frames (normals from depth); loss `0.8·L1 + 0.2·(1−SSIM) + 1.0·depth + 0.05·label CE +
  0.1·mask`; gsplat `DefaultStrategy` densification (non-trainable `part_id`, albedo, normals carried along);
  optional `PoseRefiner` (se(3) per config × part, config 0 fixed). `evaluate` / `summarize` for held-out metrics.
* `gs/background.py`: `EnvMap`, background colour per world ray direction for the ground beyond 2.5 m and the sky
  (B3 finding (a)). `render(..., env=)` composites it; **B5 must load `background.pt` and pass it**.
* `geometry.pixel_rays`, `init_from_points(point_R=)` (colours seen in several configurations).
* `tests/test_recon.py` (9, CPU): pixel rays, EnvMap wrap/save, compositing, depth normals of a plane, far-ground
  relabelling, pose refinement recovers a 1.5 cm offset to < 4 mm, end-to-end synthetic reconstruction
  generalises to a held-out configuration (28–34 dB). Full suite 43 passed.

**Acceptance** (held-out configurations 8 and 9; 30k iterations, 66 / 63 min on an RTX 4060 laptop):
| Task | base_camera 128² | rings 256² (capture res) | label acc (base / rings) | hand_camera 128² | Gaussians |
|---|---|---|---|---|---|
| StackCube-v1 | **30.8 dB** (32.4 / 29.2), SSIM 0.93 | **28.3 dB** (min 23.7), SSIM 0.89 | **99.3% / 99.6%** | 24.9 dB (23.7 / 26.0), SSIM 0.75 | 1.42M (1.08M table) |
| PickCube-v1 | **31.8 dB** (34.7 / 28.8), SSIM 0.94 | **28.6 dB** (min 23.7), SSIM 0.89 | **99.2% / 99.6%** | — (no hand camera) | 1.31M (1.02M table) |
Targets (TASKS.md B4): ≥ 28 dB base_camera, ≥ 26 dB capture res, ≥ 95% labels. base_camera mask IoU 0.989
(B3 raw init: 0.77; the far floor is fixed).

**Known weakness: hand camera (≈ 25 dB, not part of the acceptance).** Geometry and labels are right (IoU 0.999,
labels 99.8%); the loss is close-up texture: the wood grain the hand camera sees from a few cm is blurred, and the
table's view-dependent specular streak is missing. Main cause: only 8 hand-camera training views, so the table
patches it sees in a new configuration were only observed from the rings (≥ 0.5 m away); the degree-1 SH
residual cannot form a sharp highlight. Plan: measure it on real trajectories in B5 (mostly cubes and fingers in
view); if < ~26 dB there, capture ~40 extra configurations with only the policy cameras (0.34 s each) and/or raise
the SH degree. Asset size: 176 MB, 76% of Gaussians on the table (densification chases the wood grain).

**Shape points for C3/C6 (changed vs CLAUDE.md §6.4's first plan).** After training, a cube is ~11k faint
(opacity < 0.1) surface Gaussians around ~2.3k opaque 5 mm blobs centred ≈ 9 mm from the middle. Renders are right,
but "centres of Gaussians with opacity > 0.5" only reach ±13–15 mm on a ±20 mm cube (30% too small; collision spheres
from them would miss contacts). `gs.render.surface_points` samples the rendered surface instead: median 18.9 mm,
colours red/green as expected. `cubeA/cubeB.points.npy` (StackCube) and `cube.points.npy` (PickCube, median 18.8 mm),
512 × [xyz, rgb] in the cube frame, are committed in `artifacts/assets/<task>/` for C3.

**Open issue: floaters.** Both models have background (`table-workspace`) Gaussians hovering 3–7 cm above the table,
some coloured like a cube (red ≈ (0.95, 0.24, 0.15), opacity 0.3–0.4). They show up as small specks in every
held-out view: base_camera 25 px (StackCube) / 42 px (PickCube) over 2 views, rings ≈ 100 px per 256² view
(counted as: rendered table, captured table, rendered depth ≥ 1 cm in front, colour error > 0.15). Tiny for PSNR,
but a red 4-px speck on the table looks like a distant cube to a policy (the real cube is ~8-10 px wide in base_camera).
Likely cause: a Gaussian between some training camera and the cube gets coloured to match the cube pixels behind it,
and nothing removes it — gsplat 1.5.3's opacity reset never fires (CLAUDE.md §7.2) and the label term is weak (0.05).

**Floater fix (2026-12-05, branch `amogh/b4-floaters`).**
* Metric: `recon.floater_mask` / `floater_px` in `evaluate` (also summed per camera group by `summarize`): capture sees
  table/ground, the render puts something ≥ 1 cm in front with colour error > 0.15, and the pixel is > 2 px from any
  robot/object pixel (excludes silhouette bleed). Current PickCube model, held-out configs: base_camera 18 px per view,
  rings 0–73 px; all of it rendered as `table-workspace`, at identical pixels in both configs (world-fixed floaters:
  a cube-red and a yellow speck in base_camera).
* Fix: (1) `bounds_margin = 5 mm`: every Gaussian must stay inside its part's box of observed surface points (from
  the init back-projection, canonical frame), checked every `refine_every` steps and at the end (`outside_bounds`,
  `remove` = gsplat's op without the import). The table's top is at canonical z 0.921, so anything floating above it
  is removed; ground Gaussians stay on the ground plane. (2) Own 3DGS opacity reset (`opacity_reset`, to 0.01 every
  `reset_every` until `refine_stop`), since gsplat 1.5.3's never fires.
* Pruning the *trained* model post hoc is not the test (it removes 32k Gaussians, −0.9 dB base, nothing refills the
  holes). Retraining with both on CHTC: `chtc/recon.sub` × `chtc/recon.txt` = {PickCube, StackCube} × {prune only,
  prune + reset}; the job re-captures the configurations (seed 0) on the node, so it needs only `chtc/code.tar`.
  Laptop smoke (1,500 iters, reset every 600): runs; label/depth losses jump after a reset and recover slowly, hence
  both variants.
* **Result (CHTC, 2026-12-06, 30k iterations, held-out configs; floater_px = sum over the held-out views):**

  | Task | Variant | Gaussians | Train time | base_camera PSNR / SSIM | base floater px | hand PSNR (floater px) | rings PSNR (floater px) |
  |---|---|---|---|---|---|---|---|
  | PickCube-v1 | before fix | 1.31M | — | 31.8 / 0.94 | 36 (2 views) | — | 28.6 |
  | PickCube-v1 | prune | 1.36M | 52 min | 32.25 / 0.941 | 2 | — | 28.62 (6677) |
  | PickCube-v1 | **prune + reset** | **0.81M** | **20 min** | 32.17 / 0.941 | **0** | — | 28.24 (7739) |
  | StackCube-v1 | before fix | 1.42M | — | 30.8 / 0.93 | — | 24.9 | 28.3 |
  | StackCube-v1 | prune | 1.46M | 27 min | 30.98 / 0.928 | 2 | 24.56 (34) | 28.24 (6971) |
  | StackCube-v1 | **prune + reset** | **0.85M** | **20 min** | 30.84 / 0.927 | **0** | 24.79 (8) | 27.88 (7908) |

  **Chosen: prune + reset** (the `ReconConfig` defaults: `bounds_margin=0.005`, `opacity_reset=True`). The policy cameras
  are clean (0 floater px in base_camera, 8 in hand_camera) at the same base PSNR (−0.1 dB vs prune only, +0.4 dB vs
  before the fix on PickCube), with 40% fewer Gaussians (faster B5 rendering) and 20 min training. It costs 0.4 dB on
  the ring views, which no policy sees. **Open:** the rings still count ≈ 70 floater px per 256² view (≈ 104 views),
  no better than before the fix (0–73 px per view): not the table-top floaters (bounds pruning removes those), so
  something else, e.g. grazing views of the table edge or the ground cut; to inspect from the job outputs. It does not
  affect the policy cameras.
* Hand-camera rerun (more policy-camera configurations) dropped for now: the downstream task is PickCube
  (base_camera only, CLAUDE.md §10.3).

## B5 — renderer for trajectories

**Use** (any Episode: planner demo or generated motion; no ManiSkill needed):
```python
from gaussbridge.gs.render import load_scene, render_episode
splats = PartSplats.load("<assets>/scene.splats.pt", "cuda"); env = EnvMap.load("<assets>/background.pt", "cuda")
out = render_episode(splats, load_scene("<assets>/scene.json"), Episode.load(f), env)  # {cam: {"rgb": u8 [T,H,W,3]}}
```
* `scene.json` (next to every asset; `train_recon.py` writes it from the captures via `recon.scene_info`): static
  background part poses (table, ground) and the policy cameras (`base_camera` = fixed viewmat + K; `hand_camera` =
  K only, pose from `PandaFK.hand_camera_viewmat`). Copies for the current assets in `artifacts/assets/<task>/`.
* Per step: robot links from FK(robot_qpos, base_pose), objects from obj_pose, background static (`episode_part_T`
  [T,P,4,4]); optional `depth=True` (expected z, m) and `labels=True` (part index, −1 none). ~50 ms per 128² frame
  with 1.3M Gaussians on the RTX 4060 laptop (lit colours recomputed per frame).
* Ground truth: `sim.capture.sim_render_episode(env, ep)` sets each state (qpos + object poses, no physics step) after
  `env.reset(seed)` and renders the task's own policy cameras (`make_policy_env`, obs rgb, `sapien_cpu`).
* `scripts/eval_render.py` (acceptance + CLAUDE.md §10.2): ref 0 of the first 20 test seeds, PSNR / SSIM / LPIPS (alex)
  per frame, mean ± std over episodes, side-by-side videos (ManiSkill | ours | 4×|diff|). CHTC: `chtc/eval_render.sub`
  (needs `recon_runs/<task>_<name>.tar` from `chtc/recon.sub`; episodes come from release `data-a4-v1` by https;
  LPIPS installed in the job with `--no-deps`).

**Smoke (2 test episodes each, pre-fix B4 assets, laptop):**
| Task | Camera | PSNR | SSIM | LPIPS |
|---|---|---|---|---|
| PickCube-v1 | base_camera | 29.4 dB | 0.934 | 0.040 |
| StackCube-v1 | base_camera | 28.2 dB | 0.920 | 0.050 |
| StackCube-v1 | hand_camera | 25.5 dB | 0.787 | 0.068 |
Real trajectories are ~2 dB below the held-out configurations (31.8 / 30.8 dB): visible errors are the table floaters
(red and yellow specks, fixed in the B4 rerun) and ground grid lines the EnvMap blurs.

**Acceptance (CHTC A100, 2026-12-06; ref 0 of test seeds 20000–20019, every frame; `results/b5/`):**
| Task | Asset | Camera | PSNR (dB) | SSIM | LPIPS | worst frame | ms / frame |
|---|---|---|---|---|---|---|---|
| PickCube-v1 | **prune + reset** | base_camera | **29.23 ± 0.45** | 0.934 | 0.039 | 26.9 | 19.0 |
| PickCube-v1 | prune | base_camera | 29.21 ± 0.46 | 0.934 | 0.039 | 26.8 | 30.3 |
| StackCube-v1 | **prune + reset** | base_camera | **28.26 ± 0.41** | 0.918 | 0.046 | 25.9 | 14.5 |
| StackCube-v1 | **prune + reset** | hand_camera | **25.06 ± 0.71** | 0.779 | 0.080 | 21.0 | 14.5 |
| StackCube-v1 | prune | base_camera | 28.28 ± 0.42 | 0.918 | 0.046 | 25.8 | 22.6 |
| StackCube-v1 | prune | hand_camera | 24.52 ± 0.76 | 0.758 | 0.106 | 20.5 | 22.6 |
2,976 (PickCube) / 7,780 (StackCube) frames. Target ≥ 28 dB base_camera (CLAUDE.md §7.4): met on both tasks. The
chosen B4 variant (prune + reset) ties on base_camera, is better on the hand camera (+0.5 dB, LPIPS 0.080 vs 0.106)
and renders 1.6× faster (fewer Gaussians). Videos: `results/b5/<task>_20000_00.mp4` (ManiSkill | ours | 4×|diff|).

**Where the error is (PickCube base_camera, `prune + reset`, laptop, episode 20000_00 every 4th frame vs the 2 held-out
configurations):** ≈ 90% of the squared error is on the robot: silhouette edges (pixels within 1 px of a part
boundary: 6% of pixels, 57% of the error, ≈ 20 dB locally; ManiSkill's edges are aliased, ours are soft) and the
robot's interior (7% of pixels, 32%, 22.9 dB). Table 42 dB, sky/far ground 34 dB, no floaters. Without edge pixels
the trajectory is at 32.7 dB. Trajectories sit below held-out configurations (pooled 29.3 vs 31.1 dB) because the arm
covers more of the frame (7.3% vs 4.9% interior pixels) and its interior is 1.2 dB worse: trajectory poses
(arm reaching down to the table) are outside the 8 training configurations (rest ± 0.6 rad per joint).
Possible improvement if the DP appearance-gap arm shows it matters: add training configurations sampled from planner
train-split states (captures cost 0.34 s each). Hand camera (StackCube only, not used downstream): the table's wood
grain is blurred at a few cm (table Gaussians too coarse for the close view).

## B7 — scene-mode reconstruction (start + end captures only)

**Question:** how good is the 3D world if all we have is the two snapshots the method is conditioned on (the real use
case, CLAUDE.md §7.2 use 2), instead of the asset model built from 8 random configurations?

**What runs** (`scripts/scene_mode.py`, one test episode per job): capture the episode's **first and last state** from
every capture camera (wide + close rings + policy cameras = 53 cameras for PickCube, 54 for StackCube; a phone
walk-around stand-in), reconstruct, render **every step** of the episode from the policy cameras and compare with
ManiSkill (as B5). Three rows per episode, same ground truth:
* `asset`: the B4 asset model, not retrained (the B5 number for that episode; reference);
* `robot`: robot links taken from the asset model (a real robot is a known, fixed asset), table + ground + objects
  reconstructed from the 2 snapshots: `reconstruct(cap, fixed=asset.subset(robot links))`. Fixed parts are
  rendered (occlusion) but get zero gradients (`freeze_grads`: params and `means2d`, so gsplat never densifies them),
  no opacity reset, unbounded boxes; the returned model holds them exactly (gsplat's opacity pruning may drop a few
  transparent ones during training: `fixed_pruned`, re-added at the end);
* `full`: everything from the 2 snapshots.
Metrics per camera: PSNR / SSIM / LPIPS over all frames, over the 2 captured frames (`ends`) and the rest
(`between`: configurations never seen), and `obj_psnr` over the pixels ManiSkill labels as a task object (the
cube's hidden faces show up there). Same 20 episodes per task as B5 (first 20 `*_00` test files; StackCube has no
`20009_00`, so it ends at `20020_00`).

**Laptop smoke** (PickCube `20000_00`, 1,500 iterations only, so numbers are not results): capture 5 s, ~80 s per
reconstruction; base_camera all frames: asset 29.4 dB, robot 28.8, full 28.4 (ends 33.2: fits the 2 seen states);
`fixed_pruned` 5.8k of ~200k robot Gaussians. Tests: fixed part bit-identical after `reconstruct`, masked reset,
`freeze_grads`, `episode_configs`, segmentation render; 139 pass (excluding `test_export.py`, which needs mplib).

**CHTC:** `chtc/scene_mode.sub` × `chtc/scene_mode.txt` (40 jobs: 20 PickCube + 20 StackCube), 30k iterations
(`ReconConfig` defaults, as B4), outputs `scene_runs/<task>_<episode>.tar` = json + video
(ManiSkill | asset | robot | full).

### Results (2026-12-08, CHTC cluster 9322685, commit 0e0a7b8): 40 / 40 jobs, 20 episodes per task
Mean over episodes, all frames of each episode, vs ManiSkill (± = std over episodes). Per-episode JSON in
`results/b7/episodes/`, this table in `results/b7/summary.{md,json}`, videos (ManiSkill | asset | robot | full) for
`20000_00` in `results/b7/`; all 40 videos in `data/chtc/scene_runs/` (not in git).

| task | camera | variant | PSNR all | SSIM | LPIPS | PSNR ends (2 seen states) | PSNR between (unseen) | object-pixel PSNR | train (min) |
|---|---|---|---|---|---|---|---|---|---|
| PickCube | base | asset | 29.23 ± 0.45 | 0.934 | 0.039 | 29.79 | 29.22 | 16.2 | — |
| PickCube | base | robot | 29.18 ± 0.44 | 0.933 | 0.039 | 29.90 | 29.17 | 18.2 | 21 |
| PickCube | base | full | 29.98 ± 0.32 | 0.937 | 0.035 | 37.47 | 29.87 | 19.1 | 20 |
| StackCube | base | asset | 28.26 ± 0.41 | 0.918 | 0.046 | 28.56 | 28.26 | 18.6 | — |
| StackCube | base | robot | 28.23 ± 0.40 | 0.918 | 0.046 | 28.70 | 28.22 | 19.2 | 23 |
| StackCube | base | full | 28.90 ± 0.40 | 0.921 | 0.043 | 33.26 | 28.86 | 20.4 | 22 |
| StackCube | hand | asset | 25.06 ± 0.71 | 0.779 | 0.080 | 25.49 | 25.06 | 24.3 | — |
| StackCube | hand | robot | 25.42 ± 0.58 | 0.800 | 0.070 | 36.61 | 25.30 | 29.0 | 23 |
| StackCube | hand | full | 25.28 ± 0.52 | 0.798 | 0.069 | 39.14 | 25.12 | 28.4 | 22 |

Readings:
* **Two snapshots are enough.** With the robot taken from the asset (`robot`, the practical setting and the world used
  by gen4d), the policy views match the asset model built from 8 random configurations: base 29.18 vs 29.23 dB
  (Pick), 28.23 vs 28.26 (Stack), hand 25.42 vs 25.06; on frames never captured ("between") the same.
* **Everything from 2 snapshots (`full`) is even slightly better on base_camera** (+0.6–0.8 dB, also on unseen
  frames: 29.87 / 28.86) because the scene-specific fit also refits the robot under this episode's view set; it
  over-fits the captured states (ends 37.5 / 33.3 / 39.1 dB vs 29.9 / 28.9 / 25.1 between). Caveat for using it for
  generated motions: its robot has only seen 2 arm configurations; motions far from both may expose unseen link
  surfaces (not measured; gen4d uses `robot`).
* **Objects are the weakest pixels** (object-pixel PSNR 18–20 dB base vs ~29 for the frame), but the snapshot models
  beat the asset model there (Pick 18.2–19.1 vs 16.2; Stack hand 28.4–29.0 vs 24.3): the cube appearance comes from
  this episode's own lighting/pose.
* **Failure cases:** (1) hidden faces: a cube face never visible in either snapshot (its underside at rest, the
  sides covered by the gripper at the end) is only constrained by the 32-direction shell; it shows when the cube is
  carried and turned (object-pixel PSNR above). (2) The hand camera close to the table: the worst frames of every
  StackCube episode (≈ 22 dB, e.g. `20007_00` step 83–86) are when the hand camera looks at the table from a few cm,
  where the wood texture is blurred (the close ring sees it from 0.5 m). (3) No floater count here (`recon.py`'s
  bounds pruning and opacity reset are on, as in B4).
* Cost: one reconstruction ≈ 20–23 min on a CHTC GPU (30k iterations), captures ≈ 7–10 s.

## B6 + 4D generation — start + end captures -> many 4D trajectories (2026-12-08, `amogh/b6-4d-generation`)

**Goal:** the project's output end to end (CLAUDE.md §0): from one episode's start and end, a Gaussian world at every
step of many different motions, rendered from any camera with RGB, depth, part labels, flow and point tracks.
Until now each stage existed alone (B4/B7 worlds, C6 sampler, B5 renderer) and no generated motion had been rendered.

**Chain** (`chtc/gen4d.sh`, one test episode per job):
1. **World** from the episode's start + end captures (B7 `scene_mode.py --variants robot --save`: robot links from the
   asset, table/ground/objects from the 2 snapshots; also writes that episode's B7 row), or the asset model.
2. **Motions:** `scripts/sample.py` (Shivam, C6) with the trained model: S = 32 samples between the same start and
   the objects' end (robot end free), filters, k = 8 by farthest-point selection. Skipped while there is no model.
3. **4D:** `scripts/render_4d.py` poses the world along the reference and every sample: policy cameras + 2 novel
   orbit views (capture-ring radius, 35° elevation); per motion `<name>.4d.npz` (policy cameras: rgb, depth,
   label, optical flow, scene flow, valid mask, 2D tracks + visibility; 3D tracks), `grid.mp4` (rows = reference,
   samples; columns = cameras), `paths.png` (TCP solid, objects dashed over the start frame), `summary.json`
   (start/end error vs the reference, APD).
4. **Label check (B6 acceptance)** vs ManiSkill on the reference episode: `scripts/eval_labels.py`.

**B6 labels** (`gs/render.py`): `render_episode(..., flow=True)` renders two extra feature-channel groups per
Gaussian, alpha-normalised, where alpha > 0.5: scene flow μ_w(t+1) − μ_w(t) and optical flow = its projection in
camera(t+1) minus in camera(t) (so a moving hand camera is included). Tracks: query points = rendered **surface**
points of every moving part (`track_points` → `surface_points`: on the visible surface, not the cubes' interior
blobs), posed by FK / object poses, projected; visible = in front, inside the image, |z − rendered depth| < 1 cm.

**Laptop checks** (B4 asset models, test episode `20000_00`, one per task; not the CHTC numbers):

| task / camera | object track points on ManiSkill's mask of their part: pixel / within 1 px | robot: pixel / 1 px | warp error on moving pixels, our flow vs zero flow (0–255) | all surface pixels |
|---|---|---|---|---|
| PickCube base | 94.9% / 100% | 88.8% / 99.97% | **6.46 vs 9.55** | 0.76 vs 0.73 |
| StackCube base | 89.7% / 100% | 92.3% / 99.97% | **7.08 vs 11.47** | 0.67 vs 0.65 |
| StackCube hand | 98.6% / 100% | 92.6% / 94.8% | **4.38 vs 9.10** | 3.47 vs 6.35 |

* Tracks: within 1 px every visible object point is on its own cube. The strict-pixel rate is limited by resolution:
  a base_camera pixel is ~3.5 mm, a cube ~10 px wide, so surface points within half a pixel of its silhouette fall on
  the neighbour pixel (stricter surface sampling, alpha 0.9/0.99, or a 5 mm depth tolerance do not change this
  consistently). The close hand camera reaches 98.6%. Read the B6 "> 98%" acceptance at 1 px.
* Flow: on moving pixels it explains ManiSkill's next frame 32–52% better than zero flow (acceptance met). Over all
  surface pixels of the fixed camera it is a wash: most are static, and sub-pixel flows on slowly moving parts only
  add bilinear blur against aliased ground truth.
* Pipeline smoke with an untrained motion model (random weights from `shivam/c4-full-training`, `--no-filter`): sampler
  output → render_4d works; samples start exactly at the episode's start (µm) and the objects end exactly at its end.
  Rendering ~30–40 ms per 128² frame on the RTX 4060 laptop; a 4D bundle is ~10–25 MB per motion (policy cameras).

**CHTC:** `chtc/gen4d.sub` × `chtc/gen4d.txt` (2026-12-08: Shivam's final C4 models, `pick_v2` / `stack_v2`
`final_ema.pt`, on 3 PickCube + 3 StackCube test episodes, scene mode, object goal, S = 32, keep 8 farthest, λ = 0
as in C8/C9). The branch merges `shivam/c4-full-training`, so `git archive HEAD` carries the sampler and model code.
Only `final_ema.pt` is shipped (`motion_runs/<run>.tar.gz`, see the submit file header), not the 2.8 GB run tar.
Outputs `gen4d_runs/<task>_<episode>_<mode>_<run>.tar`.

### Results (2026-12-08, CHTC cluster 9323596, commit 6208cd7): first generated 4D trajectories
6 test episodes, world from start + end only (robot from the asset), object goal, 32 samples → filters → 8 kept by
farthest-point. Small outputs in `results/gen4d/<task>_<ep>_scene_<run>/` (grid video, start/end snapshots, path
figure, summary, sampler report, labels, scene scores; index in `results/gen4d/README.md`); the full tars (4D bundles, grid videos) are in `data/chtc/gen4d_runs/` (not in git).

| episode | accepted / 32 | APD (cm) | start, object end err | TCP end vs ref (mm) | duration (s), ref | jerk median | world PSNR base / hand (dB) | object tracks on part strict / 1 px (base; hand) | flow vs zero, moving px (base; hand) |
|---|---|---|---|---|---|---|---|---|---|
| Pick 20000_00 | 18 | 3.84 | 0 / 0 mm | 4.1–10.7 | 6.4–10.0, 8.9 | 97 | 29.4 / — | 0.89 / 1.00 | 6.5 vs 9.5 (−32%) |
| Pick 20001_00 | 21 | 4.03 | 0 / 0 mm | 2.9–11.5 | 5.4–8.8, 8.9 | 130 | 29.7 / — | 0.95 / 1.00 | 8.1 vs 14.5 (−44%) |
| Pick 20002_00 | 21 | 5.15 | 0 / 0 mm | 3.1–12.3 | 5.6–13.3, 7.2 | 194 | 29.2 / — | 0.84 / 1.00 | 8.4 vs 13.3 (−36%) |
| Stack 20000_00 | 23 | 2.62 | 0 / 0 mm | 3.4–8.0 | 6.7–11.5, 10.4 | 76 | 28.0 / 25.6 | 0.91 / 1.00; 0.98 / 1.00 | −38%; −52% |
| Stack 20001_00 | 24 | 4.02 | 0 / 0 mm | 3.7–11.7 | 7.5–11.6, 10.9 | 75 | 28.3 / 25.5 | 0.76 / 1.00; 0.96 / 1.00 | −34%; −55% |
| Stack 20002_00 | 26 | 2.91 | 0 / 0 mm | 2.2–7.6 | 6.4–11.1, 8.2 | 113 | 28.4 / 26.4 | 0.76 / 1.00; 0.98 / 1.00 | −32%; −56% |

Readings:
* **The objective works end to end:** from two snapshots, every episode yields 8 different 4D trajectories that start
  exactly at the start state and put the cubes exactly at their end pose, each rendered from the policy cameras and
  2 novel views with depth, labels, flow and tracks. Visually (grid videos, key frames) every generated motion
  reaches, grasps, carries and places/stacks the cube; approach arcs and timing differ (path figures).
* **The world from 2 snapshots is as good as the asset model:** base 29.2–29.7 dB (Pick) / 28.0–28.4 (Stack), hand
  25.5–26.4, vs asset mode (B5) 29.2 / 28.3 / 25.1.
* **Diversity:** APD 2.6–5.2 cm among the 8 kept, about the spread of the planner's own references (C8: 2.7 / 3.5 cm).
  Rejections (19–44%) all come from the grasp projection; none from penetration or joint limits.
* **Labels (B6 acceptance):** every visible object track point lands on its part within 1 px (strict pixel 76–98%:
  a cube is ~10 px wide at 128², so edge points fall on the neighbouring pixel); flow beats zero flow by 32–56% on
  moving pixels. B6 accepted at 1 px.
* **Caveats:** generated motions are far less smooth than the planner's (jerk median 75–194 vs ~3 for references,
  C8); grasps are kinematic (the projection carries the cube with the TCP), physics replay not checked here (A6's
  re-simulation export would). Cost: world ≈ 18–27 min per episode, sampling ≈ 1 s, rendering 13–18 ms per frame.

## Windows setup (Amogh, 2026-11-10; RTX 4060 Laptop 8 GB, driver 616.56)

Native Windows works for everything except the motion planner (mplib is Linux-only; ManiSkill skips it).
```powershell
conda create -n gaussbridge python=3.11 -y
$py = "$env:USERPROFILE\anaconda3\envs\gaussbridge\python.exe"
& $py -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124   # PyPI torch is CPU-only on Windows
& $py -m pip install mani_skill==3.0.1 "numpy<2" h5py gsplat==1.5.3 ninja jaxtyping rich hydra-core wandb lpips torchmetrics trimesh transforms3d pytest matplotlib
& $py -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124  # lpips pulls a new CPU torch; re-pin
# gsplat from source (needs MSVC 2022 + CUDA 12.4 nvcc; run inside a vcvars64 shell, CUDA_HOME set,
# CUDA's lib dir on LIB, TORCH_CUDA_ARCH_LIST=8.9 for an RTX 40xx):
& $py -m pip install --no-build-isolation --no-deps --force-reinstall "git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3"
```
* **Use `render_backend="sapien_cpu"` on Windows.** The default GPU backend (`sapien_cuda`) crashes with an access
  violation in `get_picture_cuda`. `sapien_cpu` still renders on the NVIDIA GPU through Vulkan (6 ms per `get_obs`
  for both StackCube cameras), just with a CPU readback.
* **The gsplat 1.5.3 PyPI wheel cannot JIT-compile on Windows:** `gsplat/cuda/_backend.py` passes the GCC flag
  `-Wno-attributes` to MSVC (`cl : D8021 invalid numeric argument`). Build from source instead (above); `setup.py`
  handles Windows flags. After that there is no compile at import time.
* Verified on this machine: StackCube rgb+depth+seg renders, `segmentation_id_map` ids match CLAUDE.md §5,
  re-render after `set_qpos` works; `test_geometry.py` + `test_trajectory.py` pass (4/4); camera-helper check of
  `test_sim_integration.py` passes (run standalone, since that file imports the planner); pytorch_kinematics FK vs
  sim link positions 3.6e-7 m (panda_v3); gsplat `rasterization` with 20 colour channels, `RGB+ED`, `packed=False`
  → render `[1,128,128,21]`, `radii [C,N,2]`, meta has `means2d`, `gaussian_ids`, `width`, `height`, `n_cameras`;
  backward works; 1.3 ms per 128² frame (1k Gaussians).

## Findings that affect everyone

* **CHTC Blackwell GPUs (RTX PRO 6000, GB10) fail with torch 2.5.1** ("no kernel image is available"). Add
  `gpus_minimum_capability = 8.0` and `gpus_maximum_capability = 9.0` to every GPU submit file. CLAUDE.md §3.5.
* `mplib` (ManiSkill's planner backend) only has Linux x86_64 wheels. On a Mac `pip install mani_skill` works
  (mplib is Linux-only in its requirements) but the motion planner cannot run. Use `docker/Dockerfile.cpu`.
* Debian bookworm's software Vulkan (Mesa 22.3) is rejected by SAPIEN 3.0.3 ("Failed to find a supported physical
  device"); Debian trixie (Mesa 25) works, so the image uses it. The driver file name differs by distro
  (`lvp_icd.json` on trixie, `lvp_icd.x86_64.json` on bookworm). Added to CLAUDE.md §3.3.
* Confirmed: env creation fails without a Vulkan device even with `render_backend="none"`.
* **CHTC GPU nodes (2026-12-03, S0.3):** Blackwell GPUs (capability 12.0) are in the GPU Lab and torch 2.5.1 cannot
  run on them → `gpus_maximum_capability = 9.0`. Most nodes we got have no NVIDIA Vulkan → ManiSkill in GPU jobs needs
  `render_backend="sapien_cpu"`. Details in S0.3 GPU above.
* **Docker Desktop on a Mac that slept:** builds (even a two-line Dockerfile) hang before step 1 and the VM clock is
  stale. Quit "Docker Desktop" (not "Docker") and reopen it; run long builds under `caffeinate -i`.
* **StackCube-v1 also defaults to `max_episode_steps=50`** (CLAUDE.md §5 only says PickCube). Our demos are
  113–260 steps, so always override it. Added to CLAUDE.md §5.
