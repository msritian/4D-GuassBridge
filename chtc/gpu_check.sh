#!/bin/bash
# S0.3 (b): does a CHTC GPU node give us CUDA in torch and NVIDIA Vulkan for ManiSkill rendering?
# usage (chtc/gpu_check.sub, or locally: docker run --gpus all ... bash chtc/gpu_check.sh)
set -uo pipefail
export HOME=$PWD  # ManiSkill writes caches under ~
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || echo "nvidia-smi: not available"
python -c "import torch; c = torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', c, torch.cuda.get_device_name(0) if c else '')"
vulkaninfo --summary 2>&1 | grep -E "deviceName|driverName" || echo "vulkaninfo: no devices"
# Why no NVIDIA Vulkan? Container runtime, which NVIDIA user-space libs were mounted, what the Vulkan loader tried.
echo "runtime: APPTAINER=${APPTAINER_CONTAINER:-} SINGULARITY=${SINGULARITY_CONTAINER:-} LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
ls /.singularity.d/libs 2>/dev/null | tr '\n' ' '; echo
ldconfig -p | grep -iE "GLX_nvidia|EGL_nvidia|nvidia-glcore|nvidia-glvkspirv|nvidia-gpucomp" || echo "ldconfig: no NVIDIA graphics libs"
VK_LOADER_DEBUG=error,warn,driver vulkaninfo --summary 2>&1 | grep -iE "nvidia|icd|error" | head -20
python - <<'EOF'
import time
import torch
import importlib.util
import gsplat
print("gsplat", gsplat.__version__, "| precompiled kernels (gsplat.csrc):", importlib.util.find_spec("gsplat.csrc") is not None)
d, n = "cuda", 1000  # 1k random Gaussians in front of an identity camera
t = time.time()
img, alpha, _ = gsplat.rasterization(
    torch.randn(n, 3, device=d) * 0.3 + torch.tensor([0, 0, 3.0], device=d), torch.randn(n, 4, device=d),
    torch.rand(n, 3, device=d) * 0.05, torch.rand(n, device=d), torch.rand(n, 3, device=d),
    torch.eye(4, device=d)[None], torch.tensor([[300.0, 0, 128], [0, 300.0, 128], [0, 0, 1]], device=d)[None], 256, 256)
torch.cuda.synchronize()
print("gsplat render", tuple(img.shape), "alpha mean", round(alpha.mean().item(), 3), "|", round(time.time() - t, 2), "s")
EOF
python - <<'EOF'
import time
import gymnasium as gym
import mani_skill.envs  # noqa: F401  (registers the tasks)
for backend in ["gpu", "sapien_cpu"]:  # NVIDIA Vulkan, then lavapipe on the CPU (fallback)
    try:
        env = gym.make("StackCube-v1", obs_mode="rgb", render_backend=backend)
        obs, _ = env.reset(seed=0)
        t = time.time()
        for _ in range(20):
            obs, *_ = env.step(env.action_space.sample())
        img = obs["sensor_data"]["base_camera"]["rgb"]
        print(backend, "ManiSkill rgb", tuple(img.shape), "mean", round(float(img.float().mean()), 1),
              "| 20 steps", round(time.time() - t, 2), "s")
        env.close()
    except Exception as e:
        print(backend, "FAILED:", repr(e))
EOF
