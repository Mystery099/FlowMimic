"""Runnable demo for the FlowMimic data paradigm.

Constructs video pairs online from static image pairs: a camera-motion trajectory is
sampled, turned into a per-frame sampling grid, and the image is inverse-sampled to
synthesise the video.

Run: python examples/demo_data_paradigm.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch

from data_paradigm import (
    WarpFieldGenerator_id_insert,
    WarpFieldGenerator_id_replace,
    WarpFieldGenerator_id_replace_cloth,
    WarpFieldGenerator_ref_sin,
    VERSION_TO_DATASET,
)

GENERATORS = (
    WarpFieldGenerator_ref_sin,
    WarpFieldGenerator_id_insert,
    WarpFieldGenerator_id_replace,
    WarpFieldGenerator_id_replace_cloth,
)

C, H, W = 3, 64, 64
NUM_FRAMES = [1, 5, 5]


def make_images(n: int = 3):
    """Three identical image batches in the model's input space, one per call."""
    torch.manual_seed(0)
    return [torch.rand(C, 1, H, W) * 2 - 1 for _ in range(n)]


def main() -> None:
    for generator_cls in GENERATORS:
        generator = generator_cls(random_seed=0)
        images = make_images()
        videos, motion_type = generator.generate_motion_videos(images, num_frames_lst=NUM_FRAMES)

        print(f"{generator_cls.__name__}")
        print(f"  motion types available: {len(generator.motion_types)}")
        print(f"  sampled motion type   : {motion_type}")
        for i, video in enumerate(videos):
            print(f"  image {i}: {NUM_FRAMES[i]} frame(s) -> {tuple(video.shape)}")
        print()

    print(f"VERSION_TO_DATASET entries: {len(VERSION_TO_DATASET)}")
    version = "image_shots_camera_motion_mimic_latent_id_replace"
    print(f"  {version} -> {VERSION_TO_DATASET[version].__name__}")


if __name__ == "__main__":
    main()
