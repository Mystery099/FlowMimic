"""Shared data-paradigm helpers and public IO re-exports.

The concrete local parquet reader and edit formatters live in :mod:`._io`.
The image/mask helpers remain here so existing dataset implementations keep
exactly the same numerical behavior and random-number call order.
"""

import logging
import random

import cv2
import numpy as np
import torch


def get_logger(name: str):
    return logging.getLogger(name)


def is_non_training_root_node(self, root_node, list_length=1):
    element_dtype_array = root_node["element_dtype_array"]
    contain_txt = "text" in element_dtype_array
    return contain_txt and list_length > 1 and root_node["batch_from_str"] == "origin"


def color_shu(self, color_tensor: torch.Tensor, intensity: float = 0.7) -> torch.Tensor:
    """Create a channel-permuted source and an unchanged color target (paper §C.10).

    Equation: task.color

    Implemented formula:
        I_abnormal = P_pi(I_original)
        image_pair=(I_abnormal,I_original); video_pair=(warp(I_abnormal),warp(I_original))

    where P_pi is a sampled nonidentity permutation of RGB channels. This helper
    returns only the abnormal image; the dataset supplies the target and motion.

    Paper / implementation: The intensity argument is clipped but does not blend the
    output; the current operation is a full channel permutation.
    """

    intensity = max(0.0, min(1.0, intensity))
    color_tensor_01 = (color_tensor + 1) / 2
    r = color_tensor_01[0:1]
    g = color_tensor_01[1:2]
    b = color_tensor_01[2:3]

    r, g, b = self.shuffle_channels(r, g, b)

    anomaly_tensor_01 = torch.cat([r, g, b], dim=0)
    anomaly_tensor = anomaly_tensor_01 * 2 - 1

    return anomaly_tensor


def shuffle_channels(self, r, g, b):
    permutations = [
        (0, 1, 2), (0, 2, 1),
        (1, 0, 2), (1, 2, 0),
        (2, 0, 1), (2, 1, 0),
    ]
    valid_permutations = [p for p in permutations if p != (0, 1, 2)]

    perm = random.choice(valid_permutations)
    channels = [r, g, b]
    return channels[perm[0]], channels[perm[1]], channels[perm[2]]


def convert_to_black_white(self, color_tensor: torch.Tensor) -> torch.Tensor:
    r = color_tensor[0:1]
    g = color_tensor[1:2]
    b = color_tensor[2:3]

    # Y = 0.299 * R + 0.587 * G + 0.114 * B
    gray_tensor = 0.299 * r + 0.587 * g + 0.114 * b
    bw_tensor = torch.cat([gray_tensor, gray_tensor, gray_tensor], dim=0)

    return bw_tensor


def extract_color(
    self,
    image_a,
    image_b,
    threshold=10,
    min_area=50,
    morph_kernel_size=3,
):
    def preprocess_image(img):
        if isinstance(img, torch.Tensor):
            if img.dtype == torch.bfloat16:
                img = img.float()
            if img.dim() == 4:
                img = img.squeeze(1)
            img = img.permute(1, 2, 0)
            img = img.cpu().numpy()
        else:
            if img.shape[0] == 3:
                img = img.transpose(1, 2, 0)
        if img.dtype != np.uint8:
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            else:
                img = img.astype(np.uint8)
        return img

    img_a = preprocess_image(image_a)
    img_b = preprocess_image(image_b)
    h, w, c = img_a.shape
    diff = cv2.absdiff(img_a, img_b)
    if diff.shape[-1] == 3:
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    else:
        diff_gray = diff
    _, binary = cv2.threshold(diff_gray, threshold, 255, cv2.THRESH_BINARY)
    kernel = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
    dilated = cv2.dilate(opened, kernel, iterations=1)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        dilated, connectivity=8
    )
    mask = np.zeros((h, w), dtype=np.uint8)
    is_sense_box = False
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area_idx = np.argmax(areas) + 1
        if areas[max_area_idx - 1] >= min_area:
            is_sense_box = True
            mask[labels == max_area_idx] = 255
    return mask, is_sense_box


from ._io import ParquetDataset  # noqa: E402
from .readers.edit_formatters import (  # noqa: E402
    EDIT_FORMATTER_TYPES,
    BaseFormatter,
    ImageItem,
    SingleRefFormatter,
    SingleRef_Task_Formatter,
)


__all__ = [
    "EDIT_FORMATTER_TYPES",
    "BaseFormatter",
    "ImageItem",
    "ParquetDataset",
    "SingleRefFormatter",
    "SingleRef_Task_Formatter",
    "color_shu",
    "convert_to_black_white",
    "extract_color",
    "get_logger",
    "is_non_training_root_node",
    "shuffle_channels",
]
