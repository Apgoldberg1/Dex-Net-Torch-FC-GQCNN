from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tyro

from .predict import crop_image, draw_grasp, load_model, predict_grasp, rescale_image, rescale_mask, TARGET_FX


@dataclass
class Config:
    """Run the FC-GQCNN parallel-jaw grasp planner on a depth image."""

    depth: Path
    """Path to a (H, W) or (H, W, 1) depth image in meters. .npy supported."""

    output: Path
    """Where to save the overlay PNG."""

    segmask: Optional[Path] = None
    """Optional binary mask of objects. .npy or .png. If omitted, every
    non-zero depth pixel is treated as object."""

    fx: float = 552.5
    """Camera horizontal focal length in pixels. Only used to draw the
    gripper width correctly; the model itself does not consume intrinsics.
    Default matches the PhoXi training camera."""

    source_fx: Optional[float] = None
    """If the depth image was captured with a different focal length than the
    training camera (~552.5 px), set this to the capture camera's fx.  The image
    will be spatially rescaled so objects appear at the same angular size the
    network was trained on.  Grasp coordinates in the output are reported in
    the *original* (pre-rescale) pixel frame."""

    crop: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    """Fraction to crop from each edge before inference: (top, bottom, left, right)."""

    weights_dir: Optional[Path] = None
    """Override the bundled FC-GQCNN-4.0-PJ weights. Default uses the weights
    shipped with this package."""


def _load_image(path: Path) -> np.ndarray:
    p = str(path)
    if p.endswith(".npy"):
        return np.load(p)
    if p.endswith(".npz"):
        f = np.load(p)
        return f[list(f.keys())[0]]
    return plt.imread(p)


def run(cfg: Config) -> None:
    depth_orig = _load_image(cfg.depth).astype(np.float32)
    if depth_orig.ndim == 2:
        depth_orig = depth_orig[..., None]

    seg = None
    if cfg.segmask is not None:
        seg = _load_image(cfg.segmask)
        if seg.ndim == 2:
            seg = seg[..., None]
        if seg.dtype.kind == "f" and seg.max() <= 1.0:
            seg = (seg * 255).astype(np.uint8)

    depth_crop = crop_image(depth_orig, cfg.crop)
    if seg is not None:
        seg = crop_image(seg, cfg.crop)

    if cfg.source_fx is not None:
        scale = TARGET_FX / cfg.source_fx
        depth = rescale_image(depth_crop, cfg.source_fx)
        if seg is not None:
            seg = rescale_mask(seg, cfg.source_fx)
    else:
        scale = 1.0
        depth = depth_crop

    model = load_model(str(cfg.weights_dir) if cfg.weights_dir else None)
    grasp = predict_grasp(model, depth, seg)

    if scale != 1.0:
        grasp.cx = int(round(grasp.cx / scale))
        grasp.cy = int(round(grasp.cy / scale))


    draw_fx = cfg.source_fx if cfg.source_fx is not None else cfg.fx

    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    d2 = depth_crop[..., 0]
    nz = d2 < np.median(d2)
    vmin = float(d2[nz].min()) if nz.any() else float(d2.min())
    vmax = float(d2.max())
    ax.imshow(d2, cmap="gray_r", vmin=vmin, vmax=vmax)
    draw_grasp(ax, grasp, fx=draw_fx)
    ax.set_title(
        f"best grasp: ({grasp.cx}, {grasp.cy})  "
        f"angle={grasp.angle:+.2f} rad  "
        f"depth={grasp.depth:.3f}m  Q={grasp.q:.3f}",
        fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(cfg.output, dpi=130, bbox_inches="tight")
    plt.close(fig)

    print(f"grasp:  center=({grasp.cx}, {grasp.cy})  "
          f"angle={grasp.angle:+.3f} rad  "
          f"depth={grasp.depth:.3f} m  Q={grasp.q:.4f}")
    print(f"wrote   {cfg.output}")


def entrypoint() -> None:
    cfg = tyro.cli(Config)
    run(cfg)


if __name__ == "__main__":
    entrypoint()
