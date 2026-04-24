"""PyTorch port of FC-GQCNN-4.0-PJ (fully-convolutional).

Output is success probabilities shape [N, H', W', A] where A is the number
of angular bins (16 here).

Input convention: `x` is raw depth image [N, 1, H, W] and `gripper_depth` is per-image
scalar gripper depth [N, 1]. The normalization `(x - gripper_depth - mean) / std`
is applied inside forward() so the caller can feed raw depth + depth bin
centers directly.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


class FCGQCNN(nn.Module):
    def __init__(
        self,
        angular_bins: int = 16,
        fc3_hidden: int = 128,
        fc4_hidden: int = 128,
        conv_out_k: int = 17,
        leaky_relu_alpha: float = 0.0,
    ):
        super().__init__()
        self.angular_bins = angular_bins
        self.leaky_relu_alpha = leaky_relu_alpha
        self.conv_out_k = conv_out_k

        # Image stream.
        # All VALID padding, LeakyReLU alpha=0 (i.e., ReLU) per checkpoint.
        self.conv1_1 = nn.Conv2d(1, 16, kernel_size=9)
        self.conv1_2 = nn.Conv2d(16, 16, kernel_size=5)
        # TF uses SAME-padding MaxPool regardless of conv padding; ceil_mode
        # replicates that for the spatial dims seen by this checkpoint.
        self.pool1_2 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.conv2_1 = nn.Conv2d(16, 16, kernel_size=5)
        self.conv2_2 = nn.Conv2d(16, 16, kernel_size=5)
        self.pool2_2 = nn.MaxPool2d(2, 2, ceil_mode=True)

        out_classes = angular_bins * 2  # pair-wise (p_fail, p_success)

        self.fc3 = nn.Conv2d(16, fc3_hidden, kernel_size=conv_out_k)
        self.fc4 = nn.Conv2d(fc3_hidden, fc4_hidden, kernel_size=1)
        self.fc5 = nn.Conv2d(fc4_hidden, out_classes, kernel_size=1)

        self.register_buffer("im_depth_sub_mean", torch.zeros(()))
        self.register_buffer("im_depth_sub_std", torch.ones(()))

    def _relu(self, x: torch.Tensor) -> torch.Tensor:
        if self.leaky_relu_alpha == 0.0:
            return F.relu(x)
        return F.leaky_relu(x, self.leaky_relu_alpha)

    def forward(self, x: torch.Tensor, gripper_depth: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [N, 1, H, W] raw depth image.
            gripper_depth: [N, 1] per-image scalar gripper depth (one depth-bin
                   center per batch row for the FC policy).

        Returns:
            success probabilities [N, H', W', angular_bins].
        """
        depth_b = gripper_depth.view(-1, 1, 1, 1)
        x = (x - depth_b - self.im_depth_sub_mean) / self.im_depth_sub_std

        x = self.pool1_2(self._relu(self.conv1_2(self._relu(self.conv1_1(x)))))
        x = self.pool2_2(self._relu(self.conv2_2(self._relu(self.conv2_1(x)))))

        x = self._relu(self.fc3(x))
        x = self._relu(self.fc4(x))
        logits = self.fc5(x)             # [N, A*2, H', W']
        logits = logits.permute(0, 2, 3, 1).contiguous()  # [N,H',W',A*2]

        N = logits.shape[0]
        Hp, Wp = logits.shape[1], logits.shape[2]
        logits = logits.view(N, Hp, Wp, self.angular_bins, 2)
        probs = F.softmax(logits, dim=-1)
        return probs[..., 1]                  # [N, H', W', A]

    @classmethod
    def from_pretrained(cls, weights_dir: str) -> "FCGQCNN":
        """Load an FCGQCNN from a weights directory containing
        ``weights.safetensors`` and ``meta.json``."""
        import json
        with open(os.path.join(weights_dir, "meta.json")) as f:
            meta = json.load(f)

        model = cls(
            angular_bins=meta["angular_bins"],
            fc3_hidden=meta["fc3_out"],
            fc4_hidden=meta["fc4_out"],
            conv_out_k=meta["conv2_2_out_hw_at_96"][0],
            leaky_relu_alpha=meta.get("leaky_relu_alpha", 0.0),
        )
        sd = load_file(os.path.join(weights_dir, "weights.safetensors"))
        model.load_state_dict(sd, strict=True)
        model.eval()
        return model
