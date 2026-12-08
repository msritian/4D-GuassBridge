"""Render-quality metrics against ManiSkill (B5, B7; CLAUDE.md §10.2): per-frame PSNR, SSIM, LPIPS and
side-by-side videos."""
import numpy as np
import torch

from gaussbridge.gs.recon import psnr, ssim


def lpips_model(device):
    try:
        import lpips
        return lpips.LPIPS(net="alex", verbose=False).to(device).eval()  # downloads AlexNet weights on first use
    except (ImportError, OSError, RuntimeError) as e:  # not installed, or no network for the weights
        print(f"LPIPS skipped: {e!r}", flush=True)
        return None


@torch.no_grad()
def frame_metrics(ours, gt, lp, device, chunk=64):
    """Per-frame PSNR, SSIM, LPIPS (alex, inputs in [-1, 1]) for uint8 [T,H,W,3] pairs."""
    a, b = ours.float().div(255).to(device), gt.float().div(255).to(device)
    out = {"psnr": [psnr(x, y) for x, y in zip(a, b)], "ssim": [float(ssim(x, y)) for x, y in zip(a, b)]}
    if lp is not None:
        vals = []
        for i in range(0, len(a), chunk):
            x, y = (z[i:i + chunk].permute(0, 3, 1, 2) * 2 - 1 for z in (a, b))
            vals += lp(x, y).flatten().tolist()
        out["lpips"] = vals
    return out


def write_video(path, gt, ours, fps=20, scale=3):
    """Rows = cameras; columns = ManiSkill | ours | 4x |difference|; nearest-neighbour upscaled."""
    import imageio
    rows = []
    for uid in gt:
        g, o = gt[uid].numpy(), ours[uid]["rgb"].numpy()
        diff = np.clip(np.abs(g.astype(np.int16) - o.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        rows.append(np.concatenate([g, o, diff], 2))
    frames = np.concatenate(rows, 1).repeat(scale, 1).repeat(scale, 2)
    imageio.mimwrite(path, frames, fps=fps, macro_block_size=1)
