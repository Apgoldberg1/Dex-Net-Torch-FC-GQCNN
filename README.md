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
SOURCE_FX = 386.5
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

`--depth` expects a path to an npz with a `depth` key or a `.npy` of an HxW depth image in meters.

The `--source-fx` flag rescales the depth image from your camera's focal length to match the training camera's fx (~552.5). Use this when your camera has different intrinsics.

Use `--crop` to remove table edges or background regions because the model expects depth images of objects on a planar surface.

## Example Usage

`examples/` contains sample depth images captured with a ZED Mini stereo camera saved at (640x360) with fx, fy = 386.5, 386.5, so we use `--source-fx 386.5`.

```bash
uv run python main.py
```

See [main.py](main.py) for a minimal script that loads a depth image, crops, rescales intrinsics, and runs grasp prediction.

![Example grasp output](example_grasp.png)

## Input Requirements

To get the best performance, it's important to match the model's expected input distribution. The image should be top-down of one or multiple objects on a planar surface and the depth values should be in meters.

### Camera Distance

The FC-GQCNN model was trained on depth images ~0.7 m from the workspace surface. Performance may degrade on images at out of distribution distances. 

### Intrinsics Rescaling

Use `rescale_image` to spatially rescale depth images from a different camera to match the PhoXi training camera's fx, fy ~ 552.5. The `--source-fx` CLI flag does this automatically.

### Depth Bin Sensitivity

During grasp inference, the FC-GQCNN model is queried at 16 depths linearly spaced between the minimum and maximum depth in the image. Extraneous large or small depth values (e.g. non-planar background) increase the max depth wasting depth bins on irrelevant depths.

Crop the image to the workspace region (use `--crop`) to keep depth bins focused on the objects.

### Grasp Depth

`grasp.depth` is the distance in meters from the camera to the gripper closing point, measured along the camera's view direction.

### Internal Normalization

The model normalizes depth internally during the forward pass: `(pixel_depth - depth_bin_center - mean) / std`, using precomputed training statistics. No external input normalization is needed.

### Segmask Filtering

An optional binary segmask restricts grasp candidates to a specific region. Predictions outside the mask are zeroed out. If omitted, all non-zero depth pixels are treated as valid grasp locations.

### Gripper Size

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
