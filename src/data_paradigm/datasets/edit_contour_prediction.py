"""Dataset classes of the FlowMimic editing-contour-prediction task (IO plumbing trimmed).

Covers the Editing Contour Prediction Task of the appendix, with an image
variant and a video variant (``Nf_*``) generated with the pixel-pair temporal
warped flow field:

* ``EditImageShotsDataset_editing_contour_prediction`` /
  ``EditImageShotsDatasetNf_editing_contour_prediction`` -- Editing Contour
  Prediction Task: the region to be edited, derived from the pixel difference
  between the source and target images, is painted with a uniform grey color
  in the training target and announced in the augmented editing / output
  captions, so the model learns to predict the editing contour as the grey
  region.

Both classes derive the editing region from the pixel difference between the
source and target images, since the object addition / removal / replacement
pairs carry no annotated editing-region masks.
"""

from typing import Any, Callable, List, Literal, Optional

import json
import random

import numpy as np
import torch
from einops import rearrange
from torch import nn

import cv2

from .._base import EDIT_FORMATTER_TYPES, ImageItem, ParquetDataset, get_logger
from ..generators.ref_sin import WarpFieldGenerator_ref_sin
from ._motion_captions import motion_caption_for


class EditImageShotsDataset_editing_contour_prediction(ParquetDataset):
    """Build editing contour prediction samples (paper: Editing Contour Prediction Task).

    Derives the editing-region mask from the grayscale difference between the
    source and target images and paints that region of the training target
    with a uniform grey color (0.5), appending the editing instruction and the
    grey-color-block output caption through bilingual augmentation strings.

    Returns a sample dict with reference images followed by the grey-painted
    target in ``frames`` (each ``[C, 1, H, W]``), plus per-item
    ``online_caption``.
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
                        + 5
                    )
                    % 2**32
                )

            try:
                rng = np.random.default_rng(seed)
                if "interleave_meta_list" in data_dict:
                    json_total_list = data_dict["interleave_meta_list"]
                    first_node = json.loads(json_total_list[0])
                    if self.is_non_training_root_node(first_node, len(json_total_list)):
                        json_total_list = json_total_list[1:]
                    json_list = json.loads(json_total_list[0])
                    if "custom_tags" in json_list:
                        if "yuansuzengshan" not in json_list["custom_tags"][0] and "yuansutihuan" not in json_list["custom_tags"][0]:
                            continue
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

    def is_non_training_root_node(self, root_node, list_length=1):
        element_dtype_array = root_node["element_dtype_array"]
        contain_txt = "text" in element_dtype_array
        return contain_txt and list_length > 1 and root_node["batch_from_str"] == "origin"

    def _find_object_difference(self, img1: np.ndarray, img3: np.ndarray, threshold: float = 0.1) -> Optional[np.ndarray]:
        if img1.shape != img3.shape:
            img3 = cv2.resize(img3, (img1.shape[1], img1.shape[0]))

        gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
        gray3 = cv2.cvtColor(img3, cv2.COLOR_RGB2GRAY)

        if gray1.shape != gray3.shape:
            gray3 = cv2.resize(gray3, (gray1.shape[1], gray1.shape[0]))

        diff = cv2.absdiff(gray1, gray3)
        diff_uint8 = diff.astype(np.uint8)

        _, thresh = cv2.threshold(diff_uint8, int(255 * threshold), 255, cv2.THRESH_BINARY)

        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        max_contour = max(contours, key=cv2.contourArea)

        mask = np.zeros_like(thresh)
        cv2.drawContours(mask, [max_contour], -1, 255, -1)

        return mask

    def extract_color(
        self,
        image_a,
        image_b,
        threshold=10,
        min_area=0,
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
        if img_a.shape != img_b.shape:
            img_b = cv2.resize(img_b, (w, h))
        img1_rgb = img_a
        img3_rgb = img_b

        if threshold > 1.0:
            threshold_rel = threshold / 255.0
        else:
            threshold_rel = threshold

        mask = self._find_object_difference(img1_rgb, img3_rgb, threshold=threshold_rel)

        is_sense_box = False
        if mask is not None:
            if mask.max() > 1:
                mask = (mask > 0).astype(np.uint8)
            mask_area = mask.sum()
            if mask_area > min_area:
                is_sense_box = True
            else:
                mask = np.zeros((h, w), dtype=np.uint8)
                is_sense_box = False
        else:
            mask = np.zeros((h, w), dtype=np.uint8)

            is_sense_box = False
        ori_mask = np.zeros_like(mask)
        ori_mask[mask > 0.5] = 1

        return mask, is_sense_box

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Each image may have a different shape
        # Images are also unified into the c,t,h,w form; here it is still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        if "watermark" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1], images_tensor[0]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # results["frames"] is a list
        # results["items"] = items
        results["frames"] = images_tensor

        # fake latent
        latent_h = images_tensor[0].shape[-2] // 16
        latent_w = images_tensor[0].shape[-1] // 16
        latent = torch.empty((96, img_count, latent_h, latent_w)).type(
            torch.bfloat16
        )  # [c,T,latent_h,latent_w]
        results["latent"] = rearrange(latent, "c f h w -> f h w c")
        results["fake_latent"] = True

        # each shot has a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # arbitrary
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)
        results["num_items"] = img_count
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        results["task_id"] = 1
        # is_replace = "替换" in edit_caption.lower() or "replace" in edit_caption.lower()

        if "yuansutihuan" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1].clone(), images_tensor[0].clone()
            shot_caption[0], shot_caption[1] = shot_caption[1], shot_caption[0]
            shot_caption = [cap.replace("1", "temp").replace("2", "1").replace("temp", "2") for cap in shot_caption]
            edit_caption = edit_caption.replace("1", "temp").replace("2", "1").replace("temp", "2")

        if images_tensor[0].shape == images_tensor[-1].shape:
            image_tensor_one = images_tensor[0].clone()
            image_tensor_two = images_tensor[-1].clone()
            image_tensor_ori_one = (((image_tensor_one.clip(-1, 1) * 0.5 + 0.5) * 255))
            image_tensor_ori_two = (((image_tensor_two.clip(-1, 1) * 0.5 + 0.5) * 255))
            mask, is_sense_box = self.extract_color(image_tensor_ori_one, image_tensor_ori_two)
            mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).expand_as(images_tensor[-1]).type(torch.bfloat16)
            color_edit_contour_tensor = 0.5 * torch.ones_like(images_tensor[-1]).type(torch.bfloat16)
            images_tensor[-1] = images_tensor[0].clone() * (1 - mask) + color_edit_contour_tensor.clone() * mask
            edit_caption = edit_caption + " " + rng.choice(["对于上述编辑指令，将图1里需要被编辑的区域涂成相同的灰色。", "For the above editing instruction, paint the region from image 1 that needs to be edited with the same grey color."])
            output_caption = shot_caption[0] + " " + rng.choice(["画面里有灰色颜色块。", "There is a grey color block region in the image."])
        else:
            is_sense_box = False
        results["ref_image_index"] = 0
        if n_ref < 3 and images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape and is_sense_box:
            results["is_insert"] = True
            if random.random() < 0.1:
                shot_caption[0] = ""
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + output_caption
            else:
                shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption
        results["custom_tags"] = custom_tags[0]
        return results


class EditImageShotsDatasetNf_editing_contour_prediction(ParquetDataset):
    """Build video editing contour prediction samples (paper: Editing Contour Prediction Task).

    Derives the editing-region mask from the grayscale difference between the
    first image and the target image, paints that region of the training
    target with a uniform grey color (0.5), and applies the same motion
    generator to the reference and grey-painted target so both stay
    pixel-aligned; the editing / output captions are augmented accordingly and
    the motion type is described in the per-shot captions.

    Returns a sample dict with ``frames`` in ``[C, T, H, W]`` layout and
    per-item ``online_caption``; the target is the last item.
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
        self.motion_generator = WarpFieldGenerator_ref_sin(
            random_seed=seed
        )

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
                if "interleave_meta_list" in data_dict:
                    json_total_list = data_dict["interleave_meta_list"]
                    first_node = json.loads(json_total_list[0])
                    if self.is_non_training_root_node(first_node, len(json_total_list)):
                        json_total_list = json_total_list[1:]
                    json_list = json.loads(json_total_list[0])
                    if "custom_tags" in json_list:
                        if "yuansuzengshan" not in json_list["custom_tags"][0] and "yuansutihuan" not in json_list["custom_tags"][0]:
                            continue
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

    def is_non_training_root_node(self, root_node, list_length=1):
        element_dtype_array = root_node["element_dtype_array"]
        contain_txt = "text" in element_dtype_array
        return contain_txt and list_length > 1 and root_node["batch_from_str"] == "origin"

    def _find_object_difference(self, img1: np.ndarray, img3: np.ndarray, threshold: float = 0.1) -> Optional[np.ndarray]:
        if img1.shape != img3.shape:
            img3 = cv2.resize(img3, (img1.shape[1], img1.shape[0]))

        gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
        gray3 = cv2.cvtColor(img3, cv2.COLOR_RGB2GRAY)

        if gray1.shape != gray3.shape:
            gray3 = cv2.resize(gray3, (gray1.shape[1], gray1.shape[0]))

        diff = cv2.absdiff(gray1, gray3)
        diff_uint8 = diff.astype(np.uint8)

        _, thresh = cv2.threshold(diff_uint8, int(255 * threshold), 255, cv2.THRESH_BINARY)

        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        max_contour = max(contours, key=cv2.contourArea)

        mask = np.zeros_like(thresh)
        cv2.drawContours(mask, [max_contour], -1, 255, -1)

        return mask

    def extract_color(
        self,
        image_a,
        image_b,
        threshold=10,
        min_area=0,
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
        if img_a.shape != img_b.shape:
            img_b = cv2.resize(img_b, (w, h))
        img1_rgb = img_a
        img3_rgb = img_b

        if threshold > 1.0:
            threshold_rel = threshold / 255.0
        else:
            threshold_rel = threshold

        mask = self._find_object_difference(img1_rgb, img3_rgb, threshold=threshold_rel)

        is_sense_box = False
        if mask is not None:
            if mask.max() > 1:
                mask = (mask > 0).astype(np.uint8)
            mask_area = mask.sum()
            if mask_area > min_area:
                is_sense_box = True
            else:
                mask = np.zeros((h, w), dtype=np.uint8)
                is_sense_box = False
        else:
            mask = np.zeros((h, w), dtype=np.uint8)
            is_sense_box = False
        ori_mask = np.zeros_like(mask)
        ori_mask[mask > 0.5] = 1

        return mask, is_sense_box

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Each image may have a different shape
        # Images are also unified into the c,t,h,w form; here it is still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        if "watermark" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1], images_tensor[0]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot has a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        # results["frames"] is a list
        # results["items"] = items
        if "yuansutihuan" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1].clone(), images_tensor[0].clone()
            shot_caption[0], shot_caption[1] = shot_caption[1], shot_caption[0]
            shot_caption = [cap.replace("1", "temp").replace("2", "1").replace("temp", "2") for cap in shot_caption]
            edit_caption = edit_caption.replace("1", "temp").replace("2", "1").replace("temp", "2")
        if images_tensor[0].shape == images_tensor[-1].shape:
            task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
            image_tensor_one = images_tensor[0].clone()
            image_tensor_two = images_tensor[-1].clone()
            image_tensor_ori_one = (((image_tensor_one.clip(-1, 1) * 0.5 + 0.5) * 255))
            image_tensor_ori_two = (((image_tensor_two.clip(-1, 1) * 0.5 + 0.5) * 255))
            mask, is_sense_box = self.extract_color(image_tensor_ori_one, image_tensor_ori_two)
            mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).expand_as(images_tensor[-1]).type(torch.bfloat16)
            color_edit_contour_tensor = 0.5 * torch.ones_like(images_tensor[-1]).type(torch.bfloat16)
            images_tensor[-1] = images_tensor[0].clone() * (1 - mask) + color_edit_contour_tensor.clone() * mask
            edit_caption = edit_caption + " " + rng.choice(["对于上述编辑指令，将图1里需要被编辑的区域涂成相同的灰色。", "For the above editing instruction, paint the region from image 1 that needs to be edited with the same grey color."])
            output_caption = shot_caption[0] + " " + rng.choice(["画面里有灰色颜色块。", "There is a grey color block region in the image."])
            motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
            num_frames_lst = [1] * len(images_tensor)
            results["ref_image_index"] = 0
            num_frames_lst[0] = motion_num_frames
            num_frames_lst[-1] = motion_num_frames
            num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
            num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
            motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
        else:
            is_sense_box = False
        results["ref_image_index"] = 0

        if n_ref < 3 and is_sense_box and motion_videos[results["ref_image_index"]].shape == motion_videos[-1].shape:
            results["motion"] = True
            if random.random() < 0.1:
                shot_caption[0] = ""
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + output_caption
            else:
                shot_caption[-1] = edit_caption
        else:
            motion_videos, motion_type = images_tensor, None
        results["motion_type"] = motion_type if motion_type is not None else None
        results["frames"] = motion_videos
        # fake latent
        latent_h = images_tensor[0].shape[-2] // 16
        latent_w = images_tensor[0].shape[-1] // 16
        latent = torch.empty((96, img_count, latent_h, latent_w)).type(
            torch.bfloat16
        )  # [c,T,latent_h,latent_w]
        results["latent"] = rearrange(latent, "c f h w -> f h w c")
        results["fake_latent"] = True

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # arbitrary
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)
        results["online_caption_ori"] = shot_caption.copy()
        if motion_type is not None:
            for idx, caption in enumerate(shot_caption):
                motion_cap = motion_caption_for(motion_type)
                if motion_cap is not None and motion_videos[idx].shape[1] > 1:
                    shot_caption[idx] = caption + " " + rng.choice(motion_cap)
        if "motion" in results:
            results["use_mimic_latent_edit_loss"] = True
        results["online_caption"] = shot_caption
        results["custom_tags"] = custom_tags[0]
        results["num_items"] = len(shot_caption)
        results["task_id"] = 1
        return results
