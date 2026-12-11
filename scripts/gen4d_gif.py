"""Looping GIF of the generated 4D trajectories for the README (GitHub plays GIFs automatically, not videos).

Reads a gen4d grid video (`results/gen4d/<episode>/grid.mp4`: one row per motion, row 0 = planner reference,
rows 1-8 = generated, columns = cameras), takes one camera column and lays the 9 motions out as a labelled 3 x 3 grid.

usage: python scripts/gen4d_gif.py results/gen4d/StackCube-v1_20000_00_scene_stack_v2/grid.mp4 --col 2 \
           --out results/gen4d/StackCube-v1_20000_00_scene_stack_v2/motions.gif [--tile 224 --fps 10]
Needs ffmpeg on PATH.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "json", str(path)], capture_output=True, text=True, check=True)
    s = json.loads(out.stdout)["streams"][0]
    return s["width"], s["height"]


def read_frames(path, every):
    w, h = probe(path)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    return frames[::every]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--col", type=int, required=True, help="camera column of the grid video")
    ap.add_argument("--cell", type=int, default=256, help="cell size of the grid video (px)")
    ap.add_argument("--tile", type=int, default=224)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    frames = read_frames(a.grid, every=max(1, round(20 / a.fps)))
    n_rows = frames.shape[1] // a.cell
    labels = ["planner"] + [f"sample {i}" for i in range(1, n_rows)]
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    side = int(np.ceil(np.sqrt(n_rows)))
    gap = 2
    with tempfile.TemporaryDirectory() as tmp:
        for k, f in enumerate(frames):
            canvas = Image.new("RGB", (side * a.tile + (side - 1) * gap, side * a.tile + (side - 1) * gap), "white")
            for r in range(n_rows):
                cell = f[r * a.cell:(r + 1) * a.cell, a.col * a.cell:(a.col + 1) * a.cell]
                tile = Image.fromarray(cell).resize((a.tile, a.tile), Image.LANCZOS)
                d = ImageDraw.Draw(tile)
                d.rectangle([0, 0, 8 + d.textlength(labels[r], font=font), 22],
                            fill=(181, 73, 31) if r == 0 else (30, 42, 47))
                d.text((4, 3), labels[r], fill="white", font=font)
                canvas.paste(tile, ((r % side) * (a.tile + gap), (r // side) * (a.tile + gap)))
            canvas.save(f"{tmp}/f{k:04d}.png")
        pal = f"{tmp}/pal.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(a.fps), "-i", f"{tmp}/f%04d.png",
                        "-vf", "palettegen=max_colors=128:stats_mode=diff", pal], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(a.fps), "-i", f"{tmp}/f%04d.png", "-i", pal,
                        "-lavfi", "paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0",
                        a.out], check=True)
    print(a.out, f"{Path(a.out).stat().st_size / 1e6:.1f} MB, {len(frames)} frames")


if __name__ == "__main__":
    main()
