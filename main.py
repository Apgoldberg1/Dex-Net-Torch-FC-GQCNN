"""Minimal example: load a depth image, crop, rescale intrinsics, run grasp prediction."""

import numpy as np

from dex_net_inference import crop_image, load_model, predict_grasp, rescale_image, rescale_mask

SOURCE_FX = 773.0 / 2  # ZED Mini HD720 fx=773, but images are half-res (640x360)
DEPTH_PATH = "examples/blue_mount/depth.npz"

depth = np.load(DEPTH_PATH)["depth"].astype(np.float32)
depth = crop_image(depth, crop=(1/8, 1/4, 0.0, 0.0))

depth = rescale_image(depth, SOURCE_FX)

model = load_model()
grasp = predict_grasp(model, depth)

print(f"center=({grasp.cx}, {grasp.cy})  "
      f"angle={grasp.angle:+.3f} rad  "
      f"depth={grasp.depth:.3f} m  "
      f"Q={grasp.q:.4f}")
