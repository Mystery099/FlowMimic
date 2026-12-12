"""Dataset class of the FlowMimic ``recamera`` (Recamera-like) data paradigm (IO plumbing trimmed).

This is the FlowMimic appendix "Recamera-like Task" dataset class: it carries an
``EditImageShotsDatasetNf_recamera`` that configures and invokes the
``WarpFieldGenerator_recamera`` motion generator, then assembles samples/captions so
that the camera trajectory of a reference image is transferred onto the source
image.
"""

from typing import Any, Callable, List, Literal, Optional
import random

import numpy as np
import torch
from einops import rearrange
from torch import nn

from .._base import EDIT_FORMATTER_TYPES, ImageItem, ParquetDataset, get_logger

from ..generators.recamera import WarpFieldGenerator_recamera
from ._motion_captions import recamera_motion_caption_for


# C.10 · Additional Editing Tasks — Recamera-like Task (three-element in-context sample, img1=img3) · related: src/data_paradigm/generators/recamera.py
class EditImageShotsDatasetNf_recamera(ParquetDataset):
    """Construct three-clip supervision for camera-motion transfer.

    Uses the current source, a cached image as the motion reference, and a duplicate
    of the source as the target seed. ``WarpFieldGenerator_recamera`` applies light motion
    to the source and a shared trajectory to the reference and target; the cache
    must be populated before this branch runs.

    Returns a sample dict with ``frames`` in ``[C, T, H, W]`` layout and per-item
    ``online_caption``; the target is the last item. Reference selection and task
    flags follow this variant's eligibility checks.
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        name: str = None,
        shuffle: bool = True,
        infinite: bool = True,
        partition: Literal["file", "group", "item"] = "item",
        padding: bool = False,
        columns: List[str] = None,
        supp_paths: Optional[List[str]] = None,
        supp_columns: Optional[List[Optional[List[str]]]] = None,
        state_dict: dict = {},
        shard_sizes: dict = {},
        image_transform: Callable[[torch.Tensor], Any] = nn.Identity(),
        **kwargs,
    ):
        # the parameter that needs to be passed: formatter

        super().__init__(
            name=name,
            shuffle=shuffle,
            infinite=infinite,
            padding=padding,
            columns=columns,
            supp_paths=supp_paths,
            supp_columns=supp_columns,
            seed=seed,
            state_dict=state_dict,
            shard_sizes=shard_sizes,
            partition=partition,
        )

        self.logger = get_logger(self.__class__.__name__)

        self.image_transform = image_transform
        formatter_cls = EDIT_FORMATTER_TYPES[kwargs["formatter"]]
        self.formatter = formatter_cls(image_transform, **kwargs)
        self.n_camera_frame_local_edit = kwargs.get("n_camera_frame_local_edit", [13, 25, 37, 49, 61])
        self.n_camera_frame_global_edit_unknown = kwargs.get("n_camera_frame_global_edit_unknown", [13, 25, 37, 49, 61])
        self.MAX_FRAMES = 130
        self.motion_generator = WarpFieldGenerator_recamera(
            random_seed=seed
        )

        self.image_cache = None
        self.image_cache_caption = None

    def __iter__(self):
        seed = self.seed

        for data_dict in super().__iter__():
            sample_dataset_state = data_dict["dataset_state"]
            if self.seed is not None:
                seed = (
                    int(
                        self.seed
                        + self.total_sample * sample_dataset_state.epoch
                        + self.num_rows_cu[self.shards.index(sample_dataset_state.shard)]
                        + sample_dataset_state.shard_offset
                    )
                    % 2**32
                )

            try:
                rng = np.random.default_rng(seed)
                results = self.prepare_training_sample(data_dict, rng)
                results["uttid"] = data_dict["root_derived_from_uid"]
                results["dataset_state"] = sample_dataset_state
                results["fps"] = 0.0
                yield results
            except Exception as e:
                # self.logger.error(
                #     f"Error in prepare_training_sample: {e}\n{traceback.format_exc()}"
                #     f" from {sample_dataset_state.shard}"
                # )
                continue

    def prepare_training_sample(self, data_dict, rng):
        results = {}
        # Returns: [img1, img1_txt, img2, imt2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption = self.formatter(data_dict, rng)

        # the shape of each image may differ
        # images are also unified into c,t,h,w form; here still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot have a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["online_caption_ori"] = shot_caption.copy()
        results["text"] = ";".join(shot_caption)  # just for visualization

        # results["frames"] is a list
        # results["items"] = items
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        if n_ref > 0 and self.image_cache is not None:
            motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
            num_frames_lst = [motion_num_frames] * 3
            num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
            num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
            images_tensor_input = images_tensor[:1] + [self.image_cache] + images_tensor[:1]
            motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor_input, num_frames_lst=num_frames_lst)
            if len(set([v.shape[2:] for v in motion_videos])) == 1:
                results["motion"] = True
                shot_caption = shot_caption[:1] + [self.image_cache_caption] + shot_caption[:1]
            else:
                motion_videos, motion_type = images_tensor, None
        else:
            motion_videos, motion_type = images_tensor, None
        results["motion_type"] = motion_type
        results["frames"] = motion_videos

        # fake latent
        latent_h = images_tensor[0].shape[-2] // 16
        latent_w = images_tensor[0].shape[-1] // 16
        latent = torch.empty((96, img_count, latent_h, latent_w)).type(
            torch.bfloat16
        )  # [c,T,latent_h,latent_w]
        results["latent"] = rearrange(latent, "c f h w -> f h w c")
        results["fake_latent"] = True

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # written casually
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)

        if "motion" in results:
            for idx, caption in enumerate(shot_caption):
                if idx != 1:
                    if random.random() < 0.5:
                        shot_caption[idx] = ""
                else:
                    if random.random() < 0.8:
                        shot_caption[idx] = ""
            edit_caption_lst = [
                "让图1的镜头运动与图2保持一致。",
                "将图2的镜头运动轨迹应用到图1上。",
                "使图1的镜头轨迹跟随图2。",
                "Let image 1 adopt the camera movement of image 2.",
                "Transfer the camera trajectory from image 2 to image 1.",
                "Apply the camera trajectory from image 2 to image 1.",
            ]
            edit_caption = rng.choice(edit_caption_lst) if random.random() < 0.8 else ""
            if "图1" in shot_caption[0].lower() or "image1" in shot_caption[0].lower() or "image 1" in shot_caption[0].lower():
                shot_caption[0] = ""
                shot_caption[-1] = edit_caption
            else:
                shot_caption[-1] = edit_caption + shot_caption[0]
            for idx, caption in enumerate(shot_caption):
                if random.random() < 0.5:
                    motion_cap = recamera_motion_caption_for(motion_type[idx])
                    if motion_cap is not None and motion_videos[idx].shape[1] > 1:
                        shot_caption[idx] = caption + " " + rng.choice(motion_cap)

        results["online_caption"] = shot_caption
        results["num_items"] = img_count if "motion" not in results else 3
        results["task_id"] = task_id
        self.image_cache = images_tensor[1]
        self.image_cache_caption = results["online_caption_ori"][1] if n_ref > 1 else output_caption

        return results
