# Dex-Net PyTorch FC-GQ-CNN

[Original Dex-Net GQ-CNN Codebase](https://github.com/BerkeleyAutomation/gqcnn)

**Andrew Goldberg**<sup>1</sup>, **Ken Goldberg**<sup>1</sup>

<sup>1</sup>AUTOLab at the University of California, Berkeley


This repo is a PyTorch reimplementation of the Dex-Net 4.0 **Fully-Convolutional Grasp Quality Convolutional Neural Network** (FC-GQ-CNN) parallel-jaw grasp planner. The network takes a depth image and gripper depth as input and outputs grasp quality scores for 16 different angles at each pixel.

The bundled weights (`FC-GQCNN-4.0-PJ`) were converted from the original Dex-Net 4.0 TensorFlow 1.15 checkpoint (TF -> ONNX -> PyTorch), then matched with a `torch.nn.Module` implementation so they load and run as standard PyTorch. Outputs have been verified against the original codebase.

## Install

```bash
uv sync
```

or, as a library in another project:

```bash
uv add "git+https://github.com/Apgoldberg1/Dex-Net-Torch-FC-GQCNN"

```

## Python API

```python
import numpy as np
from dex_net_inference import crop_image, load_model, predict_grasp, rescale_image

# Load depth image (H x W float32, values in meters)
depth = np.load("depth.npz")["depth"].astype(np.float32)

# Optional: crop to workspace to avoid wasting depth bins on background
depth = crop_image(depth, crop=(0.125, 0.25, 0.0, 0.0))

# Rescale from your camera's focal length to match the training camera (fx ~552.5)
SOURCE_FX = 386.5  # e.g. ZED Mini HD720 at half-res: 773 / 2
depth = rescale_image(depth, SOURCE_FX)

model = load_model()
grasp = predict_grasp(model, depth)

print(f"center=({grasp.cx}, {grasp.cy})  angle={grasp.angle:+.3f} rad  "
      f"depth={grasp.depth:.3f} m  Q={grasp.q:.4f}")
```

## CLI

```bash
uv run dex-net-grasp --source-fx 386.5 --depth examples/red_gearbox/depth.npz --output out.png --crop .125 .25 0.3 0.3
```

The `--source-fx` flag rescales the depth image from your camera's focal length to match the training camera's fx (~552.5). Use this when your camera has different intrinsics.

@Andrew consider changing the behavior of the CLI to automatically rescale for half-resolution images. This would be more user-friendly and avoid confusion about how to compute the correct `--source-fx` value; camera intrinsics are often regarded as fixed properties of the camera, so users may not expect to have to adjust them for image resolution changes.

Use `--crop` to remove table edges or background regions that would otherwise waste depth bins on irrelevant depths.

@Andrew consider adding more information about depth bins; I am not sure if this is a common term in the grasping community or if it needs more explanation. Also consider a note about choosing the crop parameters (are they pixels? how are they found from depth images? etc).

@Andrew Also add a note about the depth npz format even if its just an array so its clear how to prepare depth images for the CLI. For example, if a user has a depth image in a different format (e.g. png), they may need to convert it to the expected npz format before using the CLI.

## Example Usage

`examples/` contains sample depth images captured with a ZED Mini stereo camera (HD720 native fx, fy = 773). The saved images are half-resolution (640x360), so use `--source-fx 386.5` (773/2) as the source intrinsics.

```bash
uv run python main.py
```

See [main.py](main.py) for a minimal script that loads a depth image, crops, rescales intrinsics, and runs grasp prediction.

![Example grasp output](example_grasp.png)

## Input Requirements

To get the best performance from the model, it's important to match Dex-Net's expected input distribution. The image should be top-down of one or multiple objects on a planar surface and the depth values should be in meters.

### Camera Distance

The Dex-Net model was developed on a setup with an overhead camera at ~0.7 m from the workspace surface. Results may degrade if the camera is much closer or farther, as the depth distribution will differ significantly from the training data. If your camera is at a different distance, consider rescaling the depth values to match the expected range.

### Intrinsics Rescaling

Use `rescale_image` to spatially rescale depth images from a different camera to match the PhoXi training camera's fx, fy ~ 552.5. The `--source-fx` CLI flag does this automatically.

### Depth Bin Sensitivity

The depth bin range is computed from the minimum and maximum depth values across the entire image, $[\min(D), \max(D)]$, where $D$ is the depth image. Extraneous large depth values (e.g. from table edges, background) increase the max and waste bins on irrelevant depths.

Crop the image to the workspace region (use `--crop`) to keep bins focused on the objects.

### Grasp Depth

`grasp.depth` is the distance in meters from the camera to the gripper closing point, measured along the camera's optical axis.

### Internal Normalization

The model normalizes depth internally during the forward pass: `(pixel_depth - depth_bin_center - mean) / std`, using precomputed training statistics. No external normalization is needed.

### Segmask Filtering

An optional binary segmask restricts grasp candidates to a specific region. Predictions outside the mask are zeroed out. If omitted, all non-zero depth pixels are treated as valid grasp locations.

### Gripper Size

@Andrew consider adding a note or picture of the original gripper and its dimensions. This is important for users to understand the scale of the grasps being planned.
The model plans grasps for a gripper with a 5cm max opening.

# Citation

```bibtex
@misc{goldberg2026torchgqcnn,
  title   = {Dex-Net PyTorch FC-GQ-CNN},
  author  = {Goldberg, Andrew and Goldberg, Ken},
  year    = {2026},
  url     = {https://github.com/Apgoldberg1/Dex-Net-Torch-FC-GQCNN},
}
```
