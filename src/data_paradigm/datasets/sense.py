"""Sense contour datasets (paper §3.4).

Image and video (``Nf``) sense-contour classes, restored from the repository
implementation. The original class names carried a ``_strength`` suffix; it is
dropped here so the names match the paper.

- image class: EditImageShotsDataset_sense_contour_strenth L21092-L21316
- video class: EditImageShotsDatasetNf_sense_contour_strenth L26408-L26717
"""

from typing import Any, Callable, List, Literal, Optional
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

from .._base import EDIT_FORMATTER_TYPES, ImageItem, ParquetDataset, get_logger
from ..generators.ref_sin import WarpFieldGenerator_ref_sin
from ._motion_captions import motion_caption_for


class EditImageShotsDataset_sense_contour(ParquetDataset):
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
                # if "interleave_meta_list" in data_dict:
                #     json_total_list = data_dict["interleave_meta_list"]
                #     first_node = json.loads(json_total_list[0])
                #     if self.is_non_training_root_node(first_node, len(json_total_list)):
                #         json_total_list = json_total_list[1:]
                #     json_list = json.loads(json_total_list[0])
                #     keywords = [
                #         "weizhi", "light", "beijin", "background"
                #     ]
                #     if (
                #         any(any(keyword in _ for _ in json_list["custom_tags"]) for keyword in keywords)
                #     ):
                #         continue
                results = self.prepare_training_sample(data_dict, rng)
                results["uttid"] = data_dict["root_derived_from_uid"] if "root_derived_from_uid" in data_dict else "0"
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
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(dilated, connectivity=8)
        mask = np.zeros((h, w), dtype=np.uint8)
        is_sense_box = False
        if num_labels > 1:  
            areas = stats[1:, cv2.CC_STAT_AREA] 
            max_area_idx = np.argmax(areas) + 1 
            if areas[max_area_idx - 1] >= min_area:
                is_sense_box = True
                mask[labels == max_area_idx] = 255
        return mask, is_sense_box
    
    def prepare_training_sample(self, data_dict, rng):
        results = {}

        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)
        if len(items) > 5:
            ori_mask = items[-1].image

            sense_text = items[-2] # referring expression
            items = items[:-2].copy()
        else:
            sense_text = None
            ori_mask = None
        # each image shape may differ
        # images are unified into c,t,h,w form; here still c,h,w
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

        # each shot have a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]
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
        results["task_id"] = 9
        # is_replace = "replace" in edit_caption.lower()

        if ori_mask is None:
            image_tensor_one = images_tensor[0].clone()
            image_tensor_two = images_tensor[1].clone()
            image_tensor_ori_one = (((image_tensor_one.clip(-1, 1) * 0.5 + 0.5) * 255))
            image_tensor_ori_two = (((image_tensor_two.clip(-1, 1) * 0.5 + 0.5) * 255))
            mask, is_sense_box = self.extract_color(image_tensor_ori_one, image_tensor_ori_two)
            ori_mask = torch.from_numpy(mask).type(torch.bfloat16)
            ori_mask = ori_mask.float() / 255.0
        else:
            ori_mask =ori_mask[0].float()
            is_sense_box = True
        c, f, h, w = images_tensor[0].shape

        latent_h, latent_w = h // 8, w // 8
        ori_mask_resize = torch.nn.functional.interpolate(ori_mask.unsqueeze(0).unsqueeze(0), size=(latent_h, latent_w), mode='bilinear', align_corners=False)
        ori_mask_reshape = ori_mask_resize.squeeze(0).unsqueeze(-1).expand(-1, -1, -1, 16).clone()
        ori_mask = torch.zeros_like(ori_mask_reshape)
        ori_mask[ori_mask_reshape > 0.5] = 1
        results["ori_mask"] = ori_mask.clone()

        results["ref_image_index"] = 0
        if n_ref == 1 and images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape and is_sense_box:
            results["is_insert"] = True
            if random.random() < 0.1:
                shot_caption[0] = ""
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + output_caption if output_caption != "" else edit_caption
            else:
                shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption

        if sense_text is not None:
            results["sense_text"] = sense_text
        results["custom_tags"] = custom_tags[0]
        return results


class EditImageShotsDatasetNf_sense_contour(ParquetDataset):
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
        self.n_camera_frame_local_edit = kwargs.get("n_camera_frame_local_edit", [13, 25, 37, 49])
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
                results = self.prepare_training_sample(data_dict, rng)
                results["uttid"] = data_dict["root_derived_from_uid"] if "root_derived_from_uid" in data_dict else "0"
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
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(dilated, connectivity=8)
        mask = np.zeros((h, w), dtype=np.uint8)
        is_sense_box = False
        if num_labels > 1:  
            areas = stats[1:, cv2.CC_STAT_AREA] 
            max_area_idx = np.argmax(areas) + 1 
            if areas[max_area_idx - 1] >= min_area:
                is_sense_box = True
                mask[labels == max_area_idx] = 255
        return mask, is_sense_box
    def prepare_training_sample(self, data_dict, rng):
        results = {}

        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)
        if len(items) > 5:
            ori_mask = items[-1].image

            sense_text = items[-2] # referring expression
            items = items[:-2].copy()
        else:
            sense_text = None
            ori_mask = None

        # each image shape may differ
        # images are unified into c,t,h,w form; here still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        if "watermark" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1], images_tensor[0]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot have a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        # results["frames"] is a list
        # results["items"] = items
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0

        if ori_mask is None:
            image_tensor_one = images_tensor[0].clone()
            image_tensor_two = images_tensor[1].clone()
            image_tensor_ori_one = (((image_tensor_one.clip(-1, 1) * 0.5 + 0.5) * 255))
            image_tensor_ori_two = (((image_tensor_two.clip(-1, 1) * 0.5 + 0.5) * 255))
            mask, is_sense_box = self.extract_color(image_tensor_ori_one, image_tensor_ori_two)
            mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).expand_as(images_tensor[1]).type(torch.bfloat16)
            mask = mask.float() / 127.5 - 1.0
        else:
            ori_mask = ori_mask[0].unsqueeze(0).unsqueeze(0).expand_as(images_tensor[1]).type(torch.bfloat16)
            mask = ori_mask.float() * 255 / 127.5 - 1.0
            is_sense_box = True
        ref_image_index = [i for i,v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]
        motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
        num_frames_lst = [1] * len(images_tensor)
        results["ref_image_index"] = 0
        num_frames_lst[0] = motion_num_frames
        num_frames_lst[-1] = motion_num_frames
        num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
        num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
        motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor + [mask], num_frames_lst=num_frames_lst + [num_frames_lst[-1]])
        results["ori_mask0"] = motion_videos[-1].clone()
        c, f, h, w = images_tensor[0].shape
        latent_h, latent_w = h // 8, w // 8
        # ori_mask_resize = torch.nn.functional.interpolate(motion_videos[-1], size=(latent_h, latent_w), mode='bilinear', align_corners=False)
        # ori_mask_reshape = ori_mask_resize[0, :1 + motion_num_frames // 4, :, :].unsqueeze(-1).expand(-1, -1, -1, 16).clone()
        ori_mask_resize_first_frame = torch.nn.functional.interpolate(motion_videos[-1][:, :1, :, :], size=(latent_h, latent_w), mode='bilinear', align_corners=False)
        ori_mask_resize_first_frame_reshape = ori_mask_resize_first_frame[0].unsqueeze(-1).expand(-1, -1, -1, 16).clone()
        ori_mask_resize_frames = torch.nn.functional.interpolate(motion_videos[-1][:, 1:, :, :].unsqueeze(0), size=(motion_num_frames // 4, latent_h, latent_w), mode='trilinear', align_corners=False).squeeze(0)
        ori_mask_resize_frames_reshape = ori_mask_resize_frames[0].unsqueeze(-1).expand(-1, -1, -1, 16).clone()
        ori_mask_reshape = torch.cat([ori_mask_resize_first_frame_reshape, ori_mask_resize_frames_reshape], dim=0)
        motion_videos = motion_videos[:-1]
        ori_mask = torch.zeros_like(ori_mask_reshape)
        ori_mask[ori_mask_reshape > 0] = 1
        results["ori_mask"] = ori_mask.clone()
        if n_ref == 1 and motion_videos[results["ref_image_index"]].shape == motion_videos[-1].shape and is_sense_box:
            results["motion"] = True
            if random.random() < 0.1:
                shot_caption[0] = ""
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + output_caption if output_caption != "" else edit_caption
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
        estimate_token_len = [len(cap) // 2 for cap in shot_caption]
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
        if sense_text is not None:
            results["sense_text"] = sense_text
        results["custom_tags"] = custom_tags[0]
        results["num_items"] = len(shot_caption)
        results["task_id"] = 9
        return results


class EditImageShotsDataset_sense_contour_deletion(ParquetDataset):
    """Build image deletion-mask supervision from edit differences.

    Derives a foreground mask from differences between the source and edited image
    rather than consuming a ground-truth RES mask. Exposes ``ori_mask`` and
    ``sense_text`` for the referring task. Resizes the extracted mask for
    latent-space supervision.

    Returns a sample dict with reference images followed by the target in ``frames``
    (each ``[C, 1, H, W]``), plus per-item ``online_caption``.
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
                results = self.prepare_training_sample(data_dict, rng)
                results["uttid"] = data_dict["root_derived_from_uid"] if "root_derived_from_uid" in data_dict else "0"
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
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)
        if len(items) > 5:
            ori_mask = items[-1].image

            sense_text = items[-2]
            items = items[:-2].copy()
        else:
            sense_text = None
            ori_mask = None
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

        # each shot have a caption, n_shots = n_ref + 1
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
        results["task_id"] = 45
        # is_replace = "替换" in edit_caption.lower() or "replace" in edit_caption.lower()

        if ori_mask is None:
            image_tensor_one = images_tensor[0].clone()
            image_tensor_two = images_tensor[1].clone()
            image_tensor_ori_one = (((image_tensor_one.clip(-1, 1) * 0.5 + 0.5) * 255))
            image_tensor_ori_two = (((image_tensor_two.clip(-1, 1) * 0.5 + 0.5) * 255))
            mask, is_sense_box = self.extract_color(image_tensor_ori_one, image_tensor_ori_two)
            ori_mask = torch.from_numpy(mask).type(torch.bfloat16)
            ori_mask = ori_mask.float() / 255.0
        else:
            ori_mask =ori_mask[0].float()
            is_sense_box = True
        c, f, h, w = images_tensor[0].shape

        latent_h, latent_w = h // 8, w // 8
        ori_mask_resize = torch.nn.functional.interpolate(ori_mask.unsqueeze(0).unsqueeze(0), size=(latent_h, latent_w), mode='bilinear', align_corners=False)
        ori_mask_reshape = ori_mask_resize.squeeze(0).unsqueeze(-1).expand(-1, -1, -1, 16).clone()
        ori_mask = torch.zeros_like(ori_mask_reshape)
        ori_mask[ori_mask_reshape > 0.5] = 1
        results["ori_mask"] = ori_mask.clone()

        results["ref_image_index"] = 0
        if n_ref == 1 and images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape and is_sense_box:
            results["is_insert"] = True
            if random.random() < 0.1:
                shot_caption[0] = ""
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + output_caption if output_caption != "" else edit_caption
            else:
                shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption

        if sense_text is not None:
            results["sense_text"] = sense_text
        results["custom_tags"] = custom_tags[0]
        return results


class EditImageShotsDatasetNf_sense_contour_deletion(ParquetDataset):
    """Build video deletion-mask supervision from edit differences.

    Derives a foreground mask from differences between the source and edited image
    rather than consuming a ground-truth RES mask. Exposes ``ori_mask`` and
    ``sense_text`` for the referring task. Warps the mask together with the paired
    images, then resizes it to the latent temporal/spatial layout.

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
        self.n_camera_frame_local_edit = kwargs.get("n_camera_frame_local_edit", [13, 25, 37, 49])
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
                results = self.prepare_training_sample(data_dict, rng)
                results["uttid"] = data_dict["root_derived_from_uid"] if "root_derived_from_uid" in data_dict else "0"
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
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)
        if len(items) > 5:
            ori_mask = items[-1].image

            sense_text = items[-2]
            items = items[:-2].copy()
        else:
            sense_text = None
            ori_mask = None

        # Each image may have a different shape
        # Images are also unified into the c,t,h,w form; here it is still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        if "watermark" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1], images_tensor[0]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot have a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        # results["frames"] is a list
        # results["items"] = items
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0

        if ori_mask is None:
            image_tensor_one = images_tensor[0].clone()
            image_tensor_two = images_tensor[1].clone()
            image_tensor_ori_one = (((image_tensor_one.clip(-1, 1) * 0.5 + 0.5) * 255))
            image_tensor_ori_two = (((image_tensor_two.clip(-1, 1) * 0.5 + 0.5) * 255))
            mask, is_sense_box = self.extract_color(image_tensor_ori_one, image_tensor_ori_two)
            mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).expand_as(images_tensor[1]).type(torch.bfloat16)
            mask = mask.float() / 127.5 - 1.0
        else:
            ori_mask = ori_mask[0].unsqueeze(0).unsqueeze(0).expand_as(images_tensor[1]).type(torch.bfloat16)
            mask = ori_mask.float() * 255 / 127.5 - 1.0
            is_sense_box = True
        ref_image_index = [i for i,v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]
        motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
        num_frames_lst = [1] * len(images_tensor)
        results["ref_image_index"] = 0
        num_frames_lst[0] = motion_num_frames
        num_frames_lst[-1] = motion_num_frames
        num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
        num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
        motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor + [mask], num_frames_lst=num_frames_lst + [num_frames_lst[-1]])
        c, f, h, w = images_tensor[0].shape
        latent_h, latent_w = h // 8, w // 8
        # ori_mask_resize = torch.nn.functional.interpolate(motion_videos[-1], size=(latent_h, latent_w), mode='bilinear', align_corners=False)
        # ori_mask_reshape = ori_mask_resize[0, :1 + motion_num_frames // 4, :, :].unsqueeze(-1).expand(-1, -1, -1, 16).clone()
        ori_mask_resize_first_frame = torch.nn.functional.interpolate(motion_videos[-1][:, :1, :, :], size=(latent_h, latent_w), mode='bilinear', align_corners=False)
        ori_mask_resize_first_frame_reshape = ori_mask_resize_first_frame[0].unsqueeze(-1).expand(-1, -1, -1, 16).clone()
        ori_mask_resize_frames = torch.nn.functional.interpolate(motion_videos[-1][:, 1:, :, :].unsqueeze(0), size=(motion_num_frames // 4, latent_h, latent_w), mode='trilinear', align_corners=False).squeeze(0)
        ori_mask_resize_frames_reshape = ori_mask_resize_frames[0].unsqueeze(-1).expand(-1, -1, -1, 16).clone()
        ori_mask_reshape = torch.cat([ori_mask_resize_first_frame_reshape, ori_mask_resize_frames_reshape], dim=0)
        motion_videos = motion_videos[:-1]
        ori_mask = torch.zeros_like(ori_mask_reshape)
        ori_mask[ori_mask_reshape > 0] = 1
        results["ori_mask"] = ori_mask.clone()
        if n_ref == 1 and motion_videos[results["ref_image_index"]].shape == motion_videos[-1].shape and is_sense_box:
            results["motion"] = True
            if random.random() < 0.1:
                shot_caption[0] = ""
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + output_caption if output_caption != "" else edit_caption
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
        if sense_text is not None:
            results["sense_text"] = sense_text
        results["custom_tags"] = custom_tags[0]
        results["num_items"] = len(shot_caption)
        results["task_id"] = 45
        return results
