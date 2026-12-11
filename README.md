# GaussBridge: Gaussian World Models for Diverse Start-to-Goal 4D Trajectory Generation

CS771 (Computer Vision) course project, University of Wisconsin–Madison, Fall 2026.
Aditya Kumar, Amogh Dixit, Shivam Mittal.

Given camera images of a scene at a **start** time and at a later **end** time, GaussBridge generates **many
different, realistic ways the scene could have moved in between**. Each result is a complete 3D world at every time
step. It can be rendered from any camera, with exact depth, part labels, optical flow and point tracks.

![Three generated trajectories for one start and end](report/figs/teaser.png)

*Three generated motions for the same start and end (StackCube, wrist camera, rendered from our Gaussians). All
three start from the same state and put the red cube on the green one, but they grasp at different times and take
different paths. Right: depth, part labels and optical flow rendered with the frame at t = 0.45.*

**Report:** [`report/main.pdf`](report/main.pdf) (CVPR format, 4 pages).

### Generated trajectories

Each grid shows one test scene. Top left is the motion planner's own motion, and the other 8 are motions from our
model between the **same start and end**. Everything is rendered from our Gaussians from a side view that no
training camera used. The world was rebuilt from only the start and end snapshots. Shorter motions hold their last
frame.

<table>
<tr>
<th>PickCube: lift the red cube to a goal point in the air</th>
<th>StackCube: put the red cube on the green one</th>
</tr>
<tr>
<td><img src="results/gen4d/PickCube-v1_20000_00_scene_pick_v2/motions.gif" alt="PickCube: planner motion and 8 generated motions" width="100%"></td>
<td><img src="results/gen4d/StackCube-v1_20000_00_scene_stack_v2/motions.gif" alt="StackCube: planner motion and 8 generated motions" width="100%"></td>
</tr>
</table>

All motions start at the same state and end with the cubes in the same place, but they differ in grasp timing, arm
pose, path and speed. Full videos with every camera (the policy camera, the wrist camera for StackCube, and two new
viewpoints) are in `results/gen4d/<episode>/grid.mp4` for all 6 test scenes, for example
[PickCube](results/gen4d/PickCube-v1_20000_00_scene_pick_v2/grid.mp4) and
[StackCube](results/gen4d/StackCube-v1_20000_00_scene_stack_v2/grid.mp4).
The GIFs are made with `scripts/gen4d_gif.py`.

---

## Contents

1. [Main results](#main-results)
2. [The problem](#the-problem)
3. [How it works](#how-it-works)
4. [Setting and data](#setting-and-data)
5. [Experiments and results](#experiments-and-results)
6. [Limitations and open problems](#limitations-and-open-problems)
7. [Repository layout](#repository-layout)
8. [Installation](#installation)
9. [Running the pipeline](#running-the-pipeline)
10. [Data, models and other artifacts](#data-models-and-other-artifacts)
11. [Team and contributions](#team-and-contributions)
12. [Use of AI tools](#use-of-ai-tools)
13. [References](#references)

---

## Main results

* **Rendering.** Our part-based Gaussians render new robot and cube poses at **29.2 dB PSNR** (PickCube) and
  **28.3 dB** (StackCube) against the simulator's own images. A world rebuilt from **only the start and end
  snapshots** is just as good.
* **Motion.** Every generated motion starts and ends **exactly** at the requested states. On held-out test scenes,
  96 to 99% of the planner's reference motions have a generated sample within 3 cm, and the samples are as spread
  out as the planner's own motions.
* **Robot policy.** Adding 100 of our generated motions to 10 real demonstrations raises a Diffusion Policy's
  success rate on PickCube from **2% to 82%**. That matches 100 motion-planner demonstrations (81%) and 100 real
  demonstrations (80%).
* **Full chain.** From two snapshots to 8 rendered 4D trajectories with labels takes 20 to 30 minutes per scene on
  one GPU. Almost all of that is rebuilding the world. Sampling motions takes about 1 second.

## The problem

Robot policies and video models need a lot of data that shows how scenes change over time. Real data is slow to
collect. Simulators need hand-built assets and a motion planner written for each task.

We ask a simpler question. If we only see a scene **before** and **after** something happened, can we generate the
many plausible ways it could have happened? A cube that ends up on another cube could have been grasped from
different sides, lifted to different heights and carried along different paths. All of these are valid.

**Input:** camera images of a scene at a start time and at an end time.

**Output:** many different trajectories between the two. Each one must

* start and end exactly at the observed states,
* be physically plausible (no objects passing through each other, objects only move when they are carried),
* be a complete 3D world at every step, so it can be rendered from any camera with labels for free.

**Why it is new.** Existing Gaussian world models (ManiGaussian, GWM, 4DGS-WAM) only predict forward in time from
the current state. Goal-conditioned world models such as Act2Goal work in 2D video. Systems that make robot
demonstrations from Gaussian scenes (RoboSplat, SplatSim and others) either edit an existing demonstration or call a
motion planner that needs the full scene geometry. GaussBridge learns a generative model that samples many valid
motions between two observed states.

## How it works

The method splits the problem into **appearance** (what each part looks like) and **motion** (where each part is at
each time).

```
            ┌──────────────────────────── trained once per task ─────────────────────────────┐
            │  randomised motion planner ──► many valid motions per start ──► motion model     │
            │  random robot/object arrangements ──► multi-view captures ──► part Gaussians     │
            └──────────────────────────────────────────────────────────────────────────────────┘
 per scene: start + end images ─► rebuild world as part Gaussians ─► sample S motions (start, end fixed)
          ─► physical checks + pick diverse ─► move the parts along each motion and render
          ─► RGB, depth, part labels, optical/scene flow, point tracks ─► training data for a robot policy
```

### 1. Part-based Gaussian world

* The scene is stored as 3D Gaussians, and **every Gaussian belongs to one rigid part**: a robot link, a cube or the
  table. Each part's Gaussians live in that part's own coordinate frame.
* To show the scene in a new state we move each part. A Gaussian with mean μ and covariance Σ in a part with pose
  (R, t) goes to R·μ + t with covariance R·Σ·Rᵀ. Robot link poses come from forward kinematics of the joint angles.
  No new reconstruction is needed.
* **Lighting.** The simulator's lights are fixed in the world, so a cube face gets brighter or darker as the cube
  turns (up to 50/255 in one colour channel). Normal Gaussians store a fixed colour and cannot show this. Each of our
  Gaussians stores a **base colour and a surface normal**, and its colour is recomputed from the scene's lights
  after every move, plus a small view-dependent term.
* **Reconstruction.** We capture 8 random arrangements of the robot and cubes from about 50 cameras (RGB, depth,
  part masks) and fit all parts together with one optimiser. Losses: L1, SSIM, depth, part labels and a foreground
  mask. 30k steps, about 20 minutes on one GPU. The far floor and sky are a texture behind the Gaussians.
* **Floaters.** Stray Gaussians floating above the table looked like small cubes to a policy. We remove any
  Gaussian that leaves its part's observed bounding box and reset opacities during training. This leaves zero
  floater pixels in the policy camera and 40% fewer Gaussians.
* **From two snapshots.** In the real use case only the start and end are seen. The robot is a known, fixed asset,
  so we keep its pre-built Gaussians and fit only the table and objects to the two snapshots.

Code: `src/gaussbridge/gs/` (`splats.py`, `recon.py`, `render.py`, `background.py`, `raster.py`).

### 2. Goal-conditioned motion model

* **Motion format.** A motion is resampled to 128 steps. Each step has one token per entity (the robot and up to 3
  objects), with 10 numbers: normalised joint angles and gripper for the robot, and position, rotation (6D form) and
  a "held" flag for each object. One extra number gives the motion's duration.
* **Network.** A transformer (8 blocks, width 384, about 30M parameters, DiT-style adaLN-Zero time conditioning)
  attends over all 128 × 4 motion tokens and looks at object shape tokens made from the object Gaussians.
* **Training.** Flow matching. A clean motion x₀ and noise ε are mixed as x_τ = (1 − τ)·x₀ + τ·ε, and the network
  learns to predict ε − x₀. The known parts of the motion (the start, and the end of the objects and optionally the
  robot) are never noised and are left out of the loss. We randomly hide the robot's end, so the model also works
  when only the objects' end is given. This is the setting we use, because the robot's final pose is not part of the
  task.
* **Stable training.** Two changes mattered. Standardising every feature by its training mean and standard
  deviation (13× smoother motions), and layer-normalising attention queries and keys (earlier runs diverged).
  One model per task, 50k steps, about 3 hours on one GPU.

Code: `src/gaussbridge/model/` (`dit.py`, `flow.py`, `dataset.py`, `encoders.py`, `train.py`), configs in
`configs/train/`.

### 3. Sampling and checks

* 40 integration steps from noise to a motion. After each step the known start and end are put back, so **every
  sample ends exactly at the requested state**.
* Each sample is checked. A held object must move rigidly with the gripper (we snap it to the gripper path and reject
  the sample if it then misses its end by more than 1 cm). Samples with more than 5 mm of collision or with joint
  angles out of range are rejected. About 60 to 75% of samples pass.
* From 32 samples we keep either the **most different** ones (farthest-point selection, for diverse 4D data) or the
  **most typical** one (medoid, for robot-policy data, where one consistent style per start works best).

Code: `src/gaussbridge/guidance/`, `scripts/sample.py`.

### 4. 4D rendering and labels

For every kept motion we move the parts to their poses at each step and render from the policy cameras, the wrist
camera (posed by forward kinematics) and new viewpoints, at 13 to 19 ms per frame. Because all motion is known in 3D,
we also get depth, part labels, scene flow, optical flow and 3D/2D point tracks with visibility.

Code: `src/gaussbridge/gs/render.py`, `scripts/render_4d.py`, `scripts/eval_labels.py`.

### 5. Turning motions into robot training data

A motion becomes a demonstration with actions by driving it through the simulator with end-effector position
control. We store the simulated states and actions, and drop motions that fail the task in this replay (1 of 101 for
our model). Images come either from the simulator or from our Gaussians rendering the same states.

Code: `src/gaussbridge/export/maniskill_h5.py`, `scripts/export_dp.py`.

## Setting and data

* **Simulator:** ManiSkill 3 (v3.0.1) with a Franka Panda arm, images at 128 × 128.
* **Tasks:** **PickCube** (move a cube to a random goal point) and **StackCube** (put a red cube on a green one).
  The simulator gives true motions, images and physics to compare against.
* **Training motions:** a randomised motion planner solves each task many times from the same start. Each run picks
  a grasp angle (one of four), approach and lift heights, an optional detour and a speed.

| Split | StackCube | PickCube | Use |
|---|---|---|---|
| train | 1,500 starts × 8 motions (11,925) | 1,000 × 8 (7,986) | motion model |
| val | 50 × 8 | 50 × 8 | model selection |
| test | 100 × 16 (1,588) | 100 × 16 (1,599) | all motion and render metrics |
| policy real | 100 × 1 | 100 × 1 | "real" demonstrations for the robot policy |

Start seeds never overlap between splits. The planner succeeds on 92% (StackCube) and 96% (PickCube) of attempts.

## Experiments and results

All training and evaluation ran on the UW–Madison CHTC cluster (HTCondor, NVIDIA L40S / A100 / H100 / H200 GPUs).

### Render quality

PSNR in dB against the simulator's images, 20 test motions per task, every frame. "Base" is the fixed policy
camera, "wrist" is the camera on the gripper.

| World built from | Pick base | Stack base | Stack wrist |
|---|---|---|---|
| 8 random arrangements (asset model) | 29.2 | 28.3 | 25.1 |
| start + end snapshots, robot from its asset | 29.2 | 28.2 | 25.4 |
| start + end snapshots, every part fitted | 30.0 | 28.9 | 25.3 |

* PickCube base camera: SSIM 0.93, LPIPS 0.04. Our target was 28 dB.
* About 90% of the remaining error is on the robot, mostly along its edges, where the simulator's images are aliased
  and ours are soft.
* The wrist camera is harder because it sees the table and cubes from a few centimetres.
* Fitting the robot to the two snapshots as well gains 0.6 to 0.8 dB but over-fits them: 37.5 dB on the two seen
  states vs 29.9 dB in between (PickCube).

Files: `results/b5/` (asset model), `results/b7/` (two snapshots), `results/b4/` (reconstruction), `results/lighting/`.

### Motion accuracy and diversity

Test split, 100 starts with 16 planner references each. For each start we give only the start and the objects' end,
and draw 32 samples.

| Task | Method | minADE (cm) ↓ | Coverage@3cm ↑ | Precision@3cm ↑ | APD (cm) | Gripper end (cm) ↓ | Jerk ↓ |
|---|---|---|---|---|---|---|---|
| Stack | planner references | 0 | 1.00 | 1.00 | 2.71 | 0.6 | 4 |
| Stack | straight line | 7.09 | 0.00 | 0.00 | 0 | 18.3 | 0 |
| Stack | our model, end hidden | 1.53 | 0.99 | 0.98 | 2.95 | 1.0 | 106 |
| Stack | **our model** | **1.49** | **0.99** | **0.98** | 2.88 | **0.8** | 104 |
| Pick | planner references | 0 | 1.00 | 1.00 | 3.51 | 0.4 | 3 |
| Pick | straight line | 8.17 | 0.00 | 0.00 | 0 | 12.2 | 0 |
| Pick | our model, end hidden | 2.58 | 0.78 | 0.45 | 4.83 | 15.4 | 155 |
| Pick | **our model** | **1.68** | **0.96** | **0.96** | 3.50 | **1.0** | 163 |

What the columns mean:

* **minADE:** for each reference, the average distance (gripper and cube paths) to the closest sample.
* **Coverage@3cm:** share of references that have a sample within 3 cm. **Precision@3cm:** share of samples within
  3 cm of some reference.
* **APD:** average distance between samples, a measure of diversity. The planner's own value is the target.
* **Gripper end:** distance between the sample's final gripper position and the test episode's (the robot's end is
  not given to the model).
* **Jerk:** how shaky the motion is (m²/s⁶).

Readings:

* Every object ends exactly at its goal, and the samples are as spread out as the planner's motions.
* Without the end, the model misses PickCube's random goal by 15 cm, and only 45% of its samples are near a valid
  motion.
* Collisions over 5 mm happen in at most 2% of samples.
* Our motions are much shakier than the planner's (jerk 100 to 160 vs 3 to 4).
* Pushing samples apart from collisions during sampling ("collision guidance") barely reduced collisions and made
  motions 4 to 7 times shakier, so it is off.
* Coverage within 1 cm is low (about 0.09). Samples follow planner-like paths with their own timing, heights and
  approach curves, rather than copying a reference. For comparison, the planner's own references for one start
  differ from each other by 1.7 to 2.9 cm.

Files: `results/c8/` (full tables, both goal modes), `results/c5/`.

### Full chain from two snapshots

On 6 test episodes (3 per task) we ran everything end to end: capture the start and end, rebuild the world, sample
32 motions, keep the 8 most different, render them, and check the labels against the simulator.

* All 8 motions per episode start and end exactly, and grasp, carry and place the cube.
* Spread between them: APD 2.6 to 5.2 cm, about the planner's own spread.
* Rebuilt worlds render at 28.0 to 29.7 dB (base camera) and 25.5 to 26.4 dB (wrist camera).
* Every visible point track on a cube lands on that cube within 1 pixel.
* Our optical flow explains the simulator's next frame 32 to 56% better than zero flow on moving pixels.

Files: `results/gen4d/` (per episode: start/end snapshots, grid video of all motions, gripper/cube paths, summaries,
label check). Index: [`results/gen4d/README.md`](results/gen4d/README.md).

### Training a robot policy with generated data

ManiSkill's image-based **Diffusion Policy** on PickCube, trained on 10 or 25 real demonstrations plus 100 added
motions from new start positions. Success rate in %, mean ± std over 3 training seeds, 100 test episodes each.
Our motions come from the start state and the task's goal only, with no planner.

| Added motions | 10 real, simulator images | 25 real, simulator images | 10 real, our Gaussian images | 25 real, our Gaussian images |
|---|---|---|---|---|
| none | 2 ± 1 | 5 ± 1 | | |
| 100 straight lines | 1 ± 1 | 2 ± 1 | | |
| 100 varied planner motions (the model's training data) | 31 ± 6 | 44 ± 14 | | |
| 100 consistent planner motions | 81 ± 14 | 83 ± 10 | 73 ± 3 | 79 ± 4 |
| **100 from our model** | **82 ± 2** | **82 ± 9** | 43 ± 10 | 61 ± 12 |

100 real demonstrations alone give 80 ± 5%. 300 consistent planner motions give 96 to 98%.

Readings:

* With simulator images, our motions take the policy from 2% to 82%. That matches consistent planner motions and
  100 real demonstrations. So 10 real demonstrations plus 100 generated ones do as well as 100 real ones.
* Straight-line motions do not help, so the gain comes from the motions themselves and not from having more data.
* The varied planner data the model learned from gives only 31 to 44%. A policy learns one grasp style much more
  easily than four. Picking the most typical sample per start (medoid) gives one consistent style.
* With our Gaussian images, planner motions lose only 4 to 8 points, but our motions lose 21 to 39 points. This gap
  is not explained yet. Our first guess: the model grasps the cube about 22° off its faces (the planner always grasps
  square to a face), so the cube often looks rotated in the gripper, and cube pixels are the weakest part of our
  renders (16 to 20 dB). We have not tested this.
* We tried StackCube first, but there the image-based policy stays below 12% even with 100 of ManiSkill's own
  demonstrations, so it gives no baseline to improve on.

Files: [`results/dp_runs.md`](results/dp_runs.md) (every policy run with plain descriptions), `results/a7/`.

## Limitations and open problems

* **Smoothness.** Generated motions are much shakier than the planner's. The simulator's controller smooths part of
  this when the motions are replayed.
* **Rendered images with generated motions.** See the gap in the policy table above.
* **Simulation only.** For real scenes the start and end poses of the parts would have to come from photos (masks,
  camera poses and pose fitting), not from the simulator. This was a stretch goal and is not done.
* **Two simple tasks.** Both tasks are single-arm tabletop tasks with cubes. One model is trained per task.
* **Wrist camera.** It renders at about 25 dB, below the fixed camera.

## Repository layout

```
src/gaussbridge/
  geometry.py, trajectory.py   rotations, poses, cameras, the Episode format and the 128-step motion format
  sim/          ManiSkill side: capture environments, randomised planner, extraction, physics replay, robot kinematics
  gs/           Gaussians: part-based splats with lighting, reconstruction, renderer (RGB, depth, labels, flow, tracks)
  model/        motion model: dataset, transformer, flow matching, training loop, validation
  guidance/     collision spheres, grasp projection, filters, diversity selection
  eval/         motion metrics (ADE, coverage, precision, APD, jerk), render metrics, baselines
  export/       generated motions -> ManiSkill demonstration files for Diffusion Policy
scripts/        command-line entry points (see "Running the pipeline")
chtc/           HTCondor submit files and job scripts for the CHTC cluster (*.sub, *.sh, job lists *.txt)
configs/train/  motion model training configs (one per task)
docker/         CPU image (planner data, Vulkan via Mesa) and GPU image (gsplat compiled in, Diffusion Policy)
tests/          unit tests (CPU), simulator tests (marked "sim") and GPU tests (marked "gpu")
results/        small result files: tables (json/md), figures, videos (one folder per task, see below)
report/         final report (LaTeX source, figures, compiled PDF)
artifacts/      small shared inputs: object shape points, scene files, 24 dev demos per task
```

Project notes: `CLAUDE.md` (full design and every verified fact about the tools), `TASKS.md` (task board with
acceptance tests), `progress.md` (detailed log with every measurement), `notes/` (diagrams and guide).

## Installation

Python 3.11. The simulator needs a Vulkan device.

```bash
conda create -n gaussbridge python=3.11 -y && conda activate gaussbridge
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124   # or /whl/cpu
pip install -e ".[dev]"          # add ".[gs]" for gsplat 1.5.3 (needs a CUDA toolkit)
pytest -q                        # planner tests run on Linux only (mplib)
```

Notes:

* **Linux GPU machines:** install `libvulkan1` and the NVIDIA Vulkan files in `docker/` (CLAUDE.md §3.3).
* **CPU-only machines and Macs:** use `docker/Dockerfile.cpu` (Mesa software Vulkan). On Apple Silicon run it with
  `--platform linux/amd64`.
* **Windows:** the simulator and gsplat work natively, the planner does not. gsplat must be built from source. Full
  recipe in `progress.md`, "Windows setup".
* **Cluster image:** `docker/Dockerfile.gpu`, published as `bejuzb0/gaussbridge:0.3` (gsplat compiled in, ManiSkill's
  Diffusion Policy baseline included).
* When creating ManiSkill environments on machines without NVIDIA graphics libraries, use
  `render_backend="sapien_cpu"`.

## Running the pipeline

Each step below is one script. Every script has a usage line at the top of its file. The `chtc/` folder has the
matching cluster jobs (for example `chtc/gen4d.sub` runs steps 6 to 8 for a list of test episodes).

```bash
# 1. Planner motions (Linux) and conversion to Episodes
python scripts/gen_demos.py --env-id StackCube-v1 --seed-start 0 --num-seeds 50 --refs-per-seed 8 \
    --out data/raw/StackCube-v1/shard_000
python scripts/extract_episodes.py --split train --out data/episodes/StackCube-v1 data/raw/StackCube-v1/shard_*.h5

# 2. Gaussian world: captures, reconstruction, render evaluation
python scripts/capture_assets.py --task StackCube-v1 --out data/assets/StackCube-v1/captures.pt
python scripts/train_recon.py --captures data/assets/StackCube-v1/captures.pt
python scripts/eval_render.py --assets data/assets/StackCube-v1 --episodes data/episodes/StackCube-v1/test

# 3. Motion model: training and test metrics
python scripts/train_motion.py configs/train/stackcube_v1.yaml --run runs/stack_v2
python scripts/eval_motion.py --help

# 4. World from two snapshots (one test episode)
python scripts/scene_mode.py --episode data/episodes/StackCube-v1/test/20000_00.npz \
    --assets data/assets/StackCube-v1 --variants robot --save

# 5. Sample motions between the episode's start and end
python scripts/sample.py --ckpt runs/stack_v2/final_ema.pt --episodes <dir with the episode> --out gen \
    --samples 32 --keep 8 --select farthest --lam 0

# 6. Render them as 4D trajectories and check the labels
python scripts/render_4d.py --world <world dir> --ref data/episodes/StackCube-v1/test/20000_00.npz \
    --episodes gen/ --out results/4d/StackCube-v1_20000_00
python scripts/eval_labels.py --episode data/episodes/StackCube-v1/test/20000_00.npz --world <world dir>

# 7. Robot-policy data and training
python scripts/export_dp.py --episodes gen/ --count 100 --render sim --template <real demo .json> --out gen.h5
#    then chtc/dp_mix.sub (merges real + generated demos and trains Diffusion Policy)
```

## Data, models and other artifacts

**In this repository**

| Path | What it is |
|---|---|
| `report/main.pdf` | final report |
| `results/gen4d/` | the full start + end → 4D results for 6 test episodes: snapshots, grid videos, paths, summaries |
| `results/b5/`, `results/b7/` | render quality tables and side-by-side videos (simulator, ours, difference) |
| `results/b2/` to `results/b4/` | capture contact sheets, reconstruction checks |
| `results/c5/`, `results/c8/` | motion metric tables |
| `results/dp_runs.md`, `results/a7/` | every robot-policy run, success-rate figure |
| `results/lighting/` | the measurement showing the simulator's world-fixed lighting |
| `data_stats/` | dataset statistics per task |
| `artifacts/` | object shape points, scene files, small dev datasets |

**GitHub releases** (download with `gh release download <tag> -R msritian/4D-GuassBridge`)

| Release | Contents | Size |
|---|---|---|
| `data-a4-v1` | planner datasets for both tasks: Episodes per split, raw ManiSkill files, statistics, checksums | 1.7 GB |
| `data-a6-v1` | PickCube policy demonstrations and exporter-check policy runs | 2.2 GB |
| `data-a7-v1` | demonstrations and control policy runs | 1.8 GB |

**Not public yet:** the trained Gaussian models (`scene.splats.pt`, about 0.8M Gaussians per task), the motion-model
weights (`final_ema.pt`, one per task) and the full 4D bundles (0.2 to 0.45 GB per episode). They are on CHTC
storage. Ask the team if you need them.

## Team and contributions

* **Aditya Kumar:** simulation and data. Randomised planner and datasets, physics replay, Docker images and cluster
  jobs, Diffusion Policy baseline, the exporter and all robot-policy experiments.
* **Amogh Dixit:** Gaussians and rendering. Capture setup, robot kinematics, part-based Gaussians with lighting,
  reconstruction and floater removal, renderer and labels, the world from two snapshots, and the end-to-end 4D
  chain.
* **Shivam Mittal:** motion model. Dataset, transformer, flow-matching training and its stabilisation, sampler with
  checks and selection, metrics and baselines, and the generated policy data.

All three wrote the report and presentation.

## Use of AI tools

We used Claude Code (Anthropic) as a coding assistant to write and debug code, run and summarise experiments, make
figures and draft text. We designed the project, analysed and interpreted every result and edited the text
ourselves.

## References

* Kerbl et al. 3D Gaussian Splatting for Real-Time Radiance Field Rendering. SIGGRAPH 2023.
* Ye et al. gsplat: An Open-Source Library for Gaussian Splatting. arXiv 2409.06765.
* Tao et al. ManiSkill3: GPU Parallelized Robotics Simulation and Rendering. arXiv 2410.00425.
* Lipman et al. Flow Matching for Generative Modeling. ICLR 2023.
* Peebles and Xie. Scalable Diffusion Models with Transformers (DiT). ICCV 2023.
* Janner et al. Planning with Diffusion for Flexible Behavior Synthesis (Diffuser). ICML 2022.
* Chi et al. Diffusion Policy. RSS 2023.
* Lu et al. ManiGaussian (ECCV 2024) and GWM (ICCV 2025).
* Yang et al. RoboSplat. arXiv 2504.13175. Qureshi et al. SplatSim. arXiv 2409.10161.

The full list is in the report.
