"""Single-shot grasp prediction from a depth image.

The typical workflow:

    from dex_net_inference import predict_grasp, load_model
    model = load_model()              # or: load_model("path/to/weights/dir")
    grasp = predict_grasp(model, depth, segmask)   # returns a dict
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from typing import Optional

import numpy as np
import torch
from scipy.ndimage import zoom

from .model import FCGQCNN

NUM_DEPTH_BINS = 16
BATCH = 64
STRIDE = 4
RECEP_H = 96
RECEP_W = 96
ANGULAR_BINS = 16
GRIPPER_WIDTH_M = 0.05  # ABB YuMi max opening, fixed by the dataset
TARGET_FX = 552.5 # Based on the phoxi intrinsics used in the dataset


def crop_image(image: np.ndarray,
               crop: tuple[float, float, float, float],
               ) -> np.ndarray:
    """Crop fractional edges from an image: (top, bottom, left, right)."""
    H, W = image.shape[:2]
    ct, cb, cl, cr = crop
    r0 = int(round(H * ct))
    r1 = H - int(round(H * cb))
    c0 = int(round(W * cl))
    c1 = W - int(round(W * cr))
    return image[r0:r1, c0:c1]


def rescale_image(image: np.ndarray,
                  source_fx: float,
                  target_fx: float = TARGET_FX,
                  ) -> np.ndarray:
    """Spatially rescale an image so its effective focal length matches *target_fx*.

    The scale factor is ``target_fx / source_fx``.
    """
    scale = target_fx / source_fx
    if image.ndim == 3:
        out = zoom(image, (scale, scale, 1), order=1)
    else:
        out = zoom(image, (scale, scale), order=1)
    return out.astype(np.float32)


def rescale_mask(mask: np.ndarray,
                 source_fx: float,
                 target_fx: float = TARGET_FX) -> np.ndarray:
    """Rescale a segmask with the same factor used for ``rescale_image``."""
    scale = target_fx / source_fx
    if mask.ndim == 3:
        out = zoom(mask.astype(np.float32), (scale, scale, 1), order=0)
    else:
        out = zoom(mask.astype(np.float32), (scale, scale), order=0)
    return out.astype(mask.dtype)


@dataclass
class Grasp:
    """A planar antipodal grasp returned by the FC-GQCNN."""
    cx: int             # pixel column of grasp center
    cy: int             # pixel row of grasp center
    angle: float        # rotation of grasp axis in image plane, radians
    depth: float        # gripper approach depth, meters from camera
    q: float            # network confidence, in (0, 1)

    def as_dict(self) -> dict:
        return {"cx": self.cx, "cy": self.cy, "angle": self.angle,
                "depth": self.depth, "q": self.q}


def default_weights_dir() -> str:
    """Path to the bundled FC-GQCNN-4.0-PJ weights directory."""
    with resources.as_file(
            resources.files("dex_net_inference")
            .joinpath("weights").joinpath("FC-GQCNN-4.0-PJ")) as p:
        return str(p)


def load_model(weights_dir: Optional[str] = None) -> FCGQCNN:
    """Load the FC-GQCNN. Pass a custom `weights_dir` to override the
    bundled weights."""
    if weights_dir is None:
        weights_dir = default_weights_dir()
    return FCGQCNN.from_pretrained(weights_dir)


def _sample_depth_bins(depth: np.ndarray, segmask: np.ndarray,
                       num_bins: int = NUM_DEPTH_BINS) -> np.ndarray:
    """Linear depth bins between min-depth-inside-segmask and max-depth."""
    max_d = float(depth.max())
    masked = np.ones_like(depth)
    seg = segmask > 0
    masked[seg] = depth[seg]
    min_d = float(masked.min())
    bw = (max_d - min_d) / num_bins
    return np.array([[min_d + i * bw + bw / 2] for i in range(num_bins)],
                    dtype=np.float32)


def _mask_predictions(preds: np.ndarray,
                      segmask: np.ndarray) -> np.ndarray:
    """Zero out predictions outside the object segmask."""
    H, W, _ = segmask.shape
    cropped = segmask[RECEP_H // 2: H - RECEP_H // 2,
                      RECEP_W // 2: W - RECEP_W // 2, 0]
    down = cropped[::STRIDE, ::STRIDE]
    if down.shape[0] != preds.shape[1]:
        padded = np.zeros(preds.shape[1:3])
        padded[:down.shape[0], :down.shape[1]] = down
        down = padded
    mask = down > 0
    out = np.zeros_like(preds)
    out[:, mask, :] = preds[:, mask, :]
    return out


def _index_to_grasp(idx: tuple[int, int, int, int],
                    depths: np.ndarray,
                    q: float) -> Grasp:
    im_idx, h_idx, w_idx, ang_idx = map(int, idx)
    cx = w_idx * STRIDE + RECEP_W // 2
    cy = h_idx * STRIDE + RECEP_H // 2
    ang_bw = np.pi / ANGULAR_BINS
    angle = np.pi / 2 - (ang_idx * ang_bw + ang_bw / 2)
    return Grasp(cx=cx, cy=cy, angle=float(angle),
                 depth=float(depths[im_idx, 0]), q=float(q))


def predict_grasp(model: FCGQCNN,
                  depth: np.ndarray,
                  segmask: np.ndarray | None = None) -> Grasp:
    """Return the single highest-quality grasp.

    Args:
        model: an `FCGQCNN` returned by `load_model()`.
        depth: depth image in meters, shape `(H, W)` or `(H, W, 1)`, dtype
            float32. Should be preprocessed to match phoxi intrinsics.
        segmask: binary object mask, shape `(H, W)` or `(H, W, 1)`, non-zero
            inside the object. Used to bound the depth-bin range and to mask
            the prediction volume to the object. If ``None``, all pixels
            with depth > 0 are treated as valid.

    Returns:
        The best `Grasp` across all 16 depth bins × H'×W' pixel positions ×
        16 rotation bins.

    The depth image should be an overhead view of objects on a planar surface
    at roughly 0.7m from the camera. See README.md for
    details; out-of-distribution inputs still run but quality degrades.
    """
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim == 2:
        depth = depth[..., None]
    if segmask is None:
        segmask = ((depth > 0) * 255).astype(np.uint8)
    else:
        segmask = np.asarray(segmask)
    if segmask.ndim == 2:
        segmask = segmask[..., None]
    assert depth.shape[:2] == segmask.shape[:2], \
        f"shape mismatch: depth {depth.shape} vs segmask {segmask.shape}"

    depths_bins = _sample_depth_bins(depth, segmask)
    images = np.tile(depth[None, ...], (NUM_DEPTH_BINS, 1, 1, 1))
    im_full = np.zeros((BATCH, depth.shape[0], depth.shape[1], 1),
                       dtype=np.float32)
    im_full[:NUM_DEPTH_BINS] = images
    depths_full = np.zeros((BATCH, 1), dtype=np.float32)
    depths_full[:NUM_DEPTH_BINS] = depths_bins
    im_nchw = np.transpose(im_full, (0, 3, 1, 2))

    model.eval()
    with torch.no_grad():
        probs = model(torch.from_numpy(im_nchw),
                      torch.from_numpy(depths_full)).cpu().numpy()
    probs = probs[:NUM_DEPTH_BINS]

    masked = _mask_predictions(probs, segmask)
    flat = masked.ravel()
    idx_flat = int(np.argmax(flat))
    idx = np.unravel_index(idx_flat, masked.shape)
    return _index_to_grasp(idx, depths_bins, flat[idx_flat])


def draw_grasp(ax, grasp: Grasp, fx: float, color: str = "red") -> None:
    """Overlay a single grasp on a matplotlib axes showing the depth image.

    `fx` is the camera's horizontal focal length in pixels; it determines
    the gripper's pixel-space width at the grasp's chosen approach depth.
    """
    import numpy as np
    w_px = fx * GRIPPER_WIDTH_M / grasp.depth
    ax_vec = np.array([np.cos(grasp.angle), np.sin(grasp.angle)])
    half = 0.5 * w_px
    p1 = np.array([grasp.cx, grasp.cy]) - half * ax_vec
    p2 = np.array([grasp.cx, grasp.cy]) + half * ax_vec
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], c="black", linewidth=3)
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], c=color, linewidth=1.3)
    ax.plot(grasp.cx, grasp.cy, "o", color=color, markersize=5,
            markeredgecolor="black", markeredgewidth=0.7)
