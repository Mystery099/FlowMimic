"""
Train video diffusion models.
"""

import gc
import itertools
import math
import random
import time
import cv2
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.cuda.amp as amp
import torch.nn.functional as F
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from einops import rearrange
from omegaconf import DictConfig, ListConfig
from torch import Tensor
from torch.distributed import ReduceOp, all_reduce
from torch.distributed.fsdp import BackwardPrefetch, FullyShardedDataParallel, MixedPrecision
from torch.nn.modules.utils import _triple
from torchvision.transforms import Compose, Normalize
from torchvision.utils import make_grid
from tqdm import tqdm
from utils.dependencies.Wan2_1.wan.modules.t5 import T5EncoderModel
from utils.dependencies.Wan2_1.wan.modules.vae import WanVAE

from common.config import create_dataset
from common.decorators import barrier_on_entry, global_rank_zero_only, log_on_entry, log_runtime
from common.diffusion import classifier_free_guidance_dispatcher
from common.distributed import get_device, get_local_rank, get_world_size
from common.distributed.advanced import get_data_parallel_rank, get_sequence_parallel_world_size
from common.distributed.basic import set_pg_timeouts
from common.distributed.meta_init_utils import meta_param_init_fn
from common.distributed.ops import sync_data, sync_inputs
from common.mfu import enable_flops_accumulate
from common.persistence import PersistenceMixin
from common.seed import set_seed
from common.writers import WriterMixin
import time
from data.common.na import NaEditBatchify
from data.common.parquet_sampler import create_parquet_sampler
from data.image.transforms.divisible_crop import DivisibleCrop
from data.image.transforms.na_resize import NaResize
from data.common.collection import CollectionDataset as CollectionDataset
from data.dataloader.dataloader import DataLoader
from data.text.samplers.utils import create_text_sampler
from models.dit import na
from .train import VideoDiffusionTrainer

class WanEditVideoDiffusionTrainer(VideoDiffusionTrainer, PersistenceMixin, WriterMixin):
    def configure_edit_dataloader(self, **kwargs):
        # Load downsample factors.
        vt = self.config.vae.model.get("temporal_downsample_factor", 4)
        vs = self.config.vae.model.get("spatial_downsample_factor", 8)
        pt, ph, pw = _triple(self.config.dit.model.patch_size)

        def attn_seq_shape_compute_fn(t, h, w):
            if self.use_offline_emb:
                return math.ceil(t / pt), h // ph, w // pw
            else:
                return math.ceil(((t - 1) // vt + 1) / pt), h // vs // ph, w // vs // pw

        process_func = kwargs.pop("process_func", None)

        def _process_datasets(datasets, process_func=None):
            datasets = process_func(datasets) if process_func else datasets
            if isinstance(datasets, ListConfig):
                return DictConfig({f"dataset_{i}": dataset for i, dataset in enumerate(datasets)})
            if not isinstance(datasets, DictConfig):
                raise ValueError("The input datasets must be of type DictConfig or ListConfig.")
            return datasets

        # Load state_dict
        edit_dataloader_state_dict = {}
        edit_dataloader_state_dict_all = {}
        if self.resume and not self.config.data.get("skip_load_ckpt", False):
            edit_dataloader_state_dict_all = DataLoader.load_and_merge_edit_ckpts(
                self.resume.dataloaders
            )
            if edit_dataloader_state_dict_all:
                edit_dataloader_state_dict = {
                    get_data_parallel_rank(): edit_dataloader_state_dict_all[
                        get_data_parallel_rank()
                    ]
                }

        # create edit dataset
        if self.config.data.get("edit", False):
            datasets = _process_datasets(
                datasets=self.config.data.edit.datasets, process_func=process_func
            )
            self.edit_dataset = CollectionDataset.from_list(
                datasets=[
                    create_dataset(
                        path=dataset.path,
                        seed=self.seed,
                        state_dict=edit_dataloader_state_dict,
                        parquet_sampler=create_parquet_sampler(dataset.get("parquet_sampler")),
                        text_sampler=create_text_sampler(dataset.text_sampler),
                        image_transform=Compose(
                            [
                                NaResize(
                                    resolution=dataset.resolution,
                                    mode=dataset.get("resize", "area"),
                                    downsample_only=False,
                                ),
                                DivisibleCrop((vs * ph, vs * pw)),
                                Normalize(0.5, 0.5),
                            ]
                        ),
                        use_offline_emb=True,
                        overwrite_metafile=self.config.data.get("overwrite_metafile"),
                        dataset_cfg=dataset,
                        version=dataset.get("version", "image_shots"),
                        vae_dict_identifier=dataset.get(
                            "vae_dict_identifier", "wan2_1_640p_12fps_vae_dict"
                        ),
                        **kwargs,
                        **self.config.data.edit.common,
                    )
                    for dataset in datasets.values()
                    if dataset is not None
                ],
                weights=[dataset.weight for dataset in datasets.values() if dataset is not None],
                seed=self.seed,
                state_dict=edit_dataloader_state_dict,
                name="edit",
            )

            self.edit_dataloader = DataLoader(
                dataset=self.edit_dataset,
                batch_size=None,
                num_workers=self.config.data.edit.dataloader.num_workers,
                prefetch_factor=self.config.data.edit.dataloader.prefetch_factor,
                pin_memory=True,
                pin_memory_device=str(get_device()),
                name="edit",
                state_dict=edit_dataloader_state_dict_all,
            )
            self.edit_data_iter = NaEditBatchify(
                dataset=iter(self.edit_dataloader),
                attn_seq_max_length=self.config.data.edit.get("attn_seq_max_length", None),
                attn_seq_shape_compute_fn=attn_seq_shape_compute_fn,
                use_offline_emb=True,  # no used here
                state_dict=edit_dataloader_state_dict,
                batch_size=self.config.data.edit.get("batch_size", None),
                vae_spatial_downsample_factor=vs,
            )
            # self.edit_data_iter = iter(self.edit_data_iter)
        else:
            self.edit_dataloader = itertools.cycle([])

    def configure_dataloaders(self, **kwargs):
        self.configure_edit_dataloader()

        super().configure_dataloaders(**kwargs)

    def prepare_edit_shots_input(self, batch: List[Dict[str, Any]], step: int, edit_step_num: int):
        # concatenate all reference items along the temporal axis

        # unroll
        all_items = []
        all_texts = []
        motion_sample = 0
        t_batch = []
        if self.config.data.edit_video.datasets.single_ref_0.weight > 0.0: # True
            for idx, sample in enumerate(batch):
                if "motion" in sample:     
                    if motion_sample < self.config.training.get("t_batch_motion_size", 3):
                        t_batch.append(sample)
                        self.motion_sample_cache.append(sample)
                        if len(self.motion_sample_cache) > 3:
                            del self.motion_sample_cache[0]
                        motion_sample += 1
                elif "expand_video" in sample:
                   if motion_sample < self.config.training.get("t_batch_motion_size", 3):
                        t_batch.append(sample)
                        self.motion_sample_cache.append(sample)
                        if len(self.motion_sample_cache) > 3:
                            del self.motion_sample_cache[0]
                        motion_sample += 1
                elif "outpaint_region" in sample:
                    ref_latent = sample["latents"][0].clone()
                    ref_latent = self.vae_sample_single(ref_latent)
                    ref_latent = rearrange(ref_latent, "t h w c -> c t h w").to(get_device())
                    ref_video = self.vae.decode([ref_latent])[0].float()
                    ref_video = (((ref_video.clip(-1, 1) * 0.5 + 0.5) * 255)).round().cpu().numpy().astype(np.uint8)

                    cropped_ref_video, crop_mode = self.random_crop_video(ref_video)
                    cropped_ref_video = torch.from_numpy(cropped_ref_video).float() / 127.5 - 1.0
                    cropped_ref_latent = self.vae_encode([cropped_ref_video])[0]
                    sample["latents"][0] = cropped_ref_latent


                    sample["crop_mode"] = crop_mode
                    if crop_mode == "none":
                        sample["num_items"] = 2
                        sample["online_caption"] = sample["online_caption_ref_sin"].copy()
                        sample["latents"] = sample["latents"][1:].copy()
                        sample["none"] = True
                    elif crop_mode == "recon":
                        sample["num_items"] = 2
                        sample["online_caption"] = sample["ori_caption"] + sample["ori_caption"]
                        sample["latents"] = sample["latents"][:1].copy() + sample["latents"][:1].copy()
                        sample["none"] = True
                    elif crop_mode == "moving_random_rectangle" or crop_mode == "fixed_random_rectangle":
                        sample["num_items"] = 2
                        sample["online_caption"] = sample["online_caption_inpaint_black"].copy()
                        sample["latents"] = sample["latents"][:1].copy() + sample["latents"][-1:].copy()
                        sample["none"] = True
                    if motion_sample < self.config.training.get("t_batch_motion_size", 3):
                        t_batch.append(sample)
                        motion_sample += 1
                elif len(t_batch) < self.config.training.get("t_batch_size", 10) and "is_insert" in sample:
                    t_batch.append(sample)
            if motion_sample < self.config.training.get("t_batch_motion_size", 3) and len(self.motion_sample_cache) > 0:
                for sample in self.motion_sample_cache:
                    if "latents" in sample:
                        del sample["latents"]
                t_batch.extend(self.motion_sample_cache[:self.config.training.get("t_batch_motion_size", 3) - motion_sample])
            batch = t_batch if len(t_batch) > 0 else batch

        for idx, sample in enumerate(batch):
            if "latents" not in sample:
                frames = sample[
                    "frames"
                ]  # is a list of tensor, image with c,h,w; video with c,t,h,w
                frames = [frame if frame.ndim == 4 else frame.unsqueeze(1) for frame in frames]
                all_items.extend(frames)

        # latents/text_embeddings of all items
        if len(all_items) > 0:
            all_latents = self.vae_encode(all_items)

        # split the encoded results back
        item_offset = 0
        for sample_idx, sample in enumerate(batch):
            num_items = sample["num_items"]
            if "latents" not in sample:
                sample["latents"] = all_latents[item_offset : item_offset + num_items]
                if "mask" in sample:
                    for i in range(len(sample["latents"]) - 1):
                        mask = self.add_latent_mask(sample["latents"][i], sample["task"][i], sample["mask_ratio"], sample["min_max_movement"], sample["min_max_patch_size"], sample["min_max_sub_rect"])
                        sample["latents"][i] = sample["latents"][i] * (1 - mask.to(get_device()))
                item_offset += num_items
            else:
                sample["latents"] = [latent.to(get_device()) for latent in sample["latents"]]
                for i in range(len(sample["latents"])):
                    if "mask" in sample and i == 0:
                        if self.config.training.add_latent_mask_on_ori_latent:
                            sample["latents"][i] = sample["latents"][i] * (1 - sample["mask"].to(get_device()))
                            sample["latents"][i] = self.vae_sample_single(sample["latents"][i])
                        else:
                            sample["latents"][i] = self.vae_sample_single(sample["latents"][i])
                            sample["latents"][i] = sample["latents"][i] * (1 - sample["mask_cut_channel"].to(get_device()))
                    else:
                        if sample['latents'][i].shape[-1] == 16:
                            continue
                        sample["latents"][i] = self.vae_sample_single(sample["latents"][i])
            for idx, latent in enumerate(sample["latents"][:-1]):
                if random.random() < self.config.training.ref_va:
                    sample["latents"][idx] = torch.zeros_like(latent)
        
        use_mimic_latent_edit_loss = False
        if len(batch) > 2:
            for idx, sample in enumerate(batch):
                if "use_mimic_latent_edit_loss" in sample and edit_step_num % self.config.training.get("mimic_latent_edit_loss_interval", 3) == 0 and self.config.training.use_latent_edit_kl_loss:
                    use_mimic_latent_edit_loss = True
                    mimic_latent_kl_edit_num = self.config.training.mimic_latent_edit_kl_num # 1
                    frames = sample["frames"]  
                    if mimic_latent_kl_edit_num == 1:
                        ref_tar_image_lst = [frame[:, :1] if frame.ndim == 4 else frame.unsqueeze(1) for frame in frames]
                    ref_tar_image_latent_lst = self.vae_encode(ref_tar_image_lst)
                    latent_ref = ref_tar_image_latent_lst[0].clone()
                    latent_tar = ref_tar_image_latent_lst[-1].clone()
                    sample_replace = {}
                    sample_replace["latents"] = ref_tar_image_latent_lst
                    sample_replace["num_items"] = len(ref_tar_image_latent_lst)
                    sample_replace["online_caption"] = sample["online_caption_ori"]
                    sample_replace["task_id"] = 1
                    if idx != 0:
                        batch[idx], batch[0] = batch[0], batch[idx]
                    batch[1], batch[-1] = sample_replace, batch[1]
                    break
                
        for sample in batch:
            all_texts.extend(sample["online_caption"])
        all_text_embeddings = self.text_encoder(all_texts, get_device())

        item_offset = 0
        for sample in batch:
            num_items = sample["num_items"]
            sample["text_emb"] = all_text_embeddings[item_offset : item_offset + num_items]
            item_offset += num_items

        latents = []  # list of flatten latents
        latents_shapes = []  # list of list, per-sample per-item shapes
        item_latents_shapes = []  # num_items, 3; the flattened shape of each item
        seqlens = []  # seqlen per sample
        item_seqlens = []  # seqlen per item
        target_seqlens = []  # seqlen of the target item per sample
        latents_noised = []  # list of flatten latents, each is a multi-item sample
        noises = []  # list of target flatten noise, len=B
        timesteps = []  # len = B, no repeat
        num_items = []
        sample_task_ids = []

        gt_edit_mask = [None] * len(batch)
        gt_sense_contour_mask = [None] * len(batch)

        gt_sense_text_token_start_idx = [0] * len(batch)
        gt_sense_text_token_end_idx = [0] * len(batch)

        # iterate over each sample
        first_target_noises = None
        first_target_timesteps = None
        cross_attn_mask_sample_num = 0
        for i, sample in enumerate(batch):
            if sample["task_id"] == 3:
                gt_edit_mask[i] = sample["ori_mask"].to(device=get_device())
            if sample["task_id"] == 9:
                gt_sense_contour_mask[i] = sample["ori_mask"].to(device=get_device())
                sense_text = sample["sense_text"]
                output_caption = sample["online_caption"][-1]
                if cross_attn_mask_sample_num < 3:
                    sense_text_token_start_idx, sense_text_token_end_idx = self.text_encoder.find_specific_word(output_caption, sense_text, get_device())
                    if sense_text_token_start_idx != -1 and sense_text_token_end_idx != -1 and sense_text_token_end_idx > sense_text_token_start_idx:
                        gt_sense_text_token_start_idx[i] = sense_text_token_start_idx
                        gt_sense_text_token_end_idx[i] = sense_text_token_end_idx

                        sample["task_id"] = 19
                        cross_attn_mask_sample_num += 1
            if "ori_mask0" in sample:
                self.ori_mask_cache.append(sample["ori_mask0"])
                if len(self.ori_mask_cache) > 3:
                    del self.ori_mask_cache[0]
            num_items.append(sample["num_items"])
            sample_task_ids.append(sample["task_id"])

            # sample["latents"] is a list, flatten to a sequence
            sample_flatten_latents, sample_latent_shape = na.flatten(sample["latents"])
            sample_seq_len = sample_flatten_latents.shape[0]

            latents.append(sample_flatten_latents)
            latents_shapes.append(
                sample_latent_shape.contiguous()
            )  # sample_latent_shape: [num_item, 3]
            item_latents_shapes.extend(sample_latent_shape.tolist())
            seqlens.append(sample_seq_len)
            item_seqlens.extend(sample_latent_shape.prod(-1).tolist())

            target_item_latent = sample["latents"][-1]  # [T, h, w, c]
            target_item_latent = target_item_latent.flatten(0, -2)  # [seqlens, c]
            target_item_shape = torch.tensor(sample["latents"][-1].shape[:-1], device=get_device())
            target_item_seqlens = target_item_shape.prod()

            target_noises = torch.randn_like(target_item_latent)
            target_timesteps = self.training_timesteps.sample([1], device=get_device())

            target_timesteps = self.timestep_transform(
                target_timesteps, torch.stack([target_item_shape])
            )
            
            timesteps_repeated = target_timesteps.repeat_interleave(target_item_seqlens)
            target_item_latents_noised = self.schedule.forward(
                target_item_latent, target_noises, timesteps_repeated
            )

            ref_item_latent = sample_flatten_latents[:-target_item_seqlens]
            ref_noise = torch.zeros_like(ref_item_latent)
            ref_items_shapes = torch.stack([torch.tensor(l.shape[:-1], device=get_device()) for l in sample["latents"][: -1]])  # [num_items-1, 3]
            ref_items_seqlens = ref_items_shapes.prod(-1) # [num_items-1]
            ref_timesteps = torch.zeros(size=(sample["num_items"] - 1, ), device=get_device())
            ref_timesteps_repeated = ref_timesteps.repeat_interleave(ref_items_seqlens)
            ref_item_latents_noised = self.schedule.forward(
                ref_item_latent, ref_noise, ref_timesteps_repeated
            )

            if use_mimic_latent_edit_loss:
                if i == 0:
                    first_target_item_latents_noised = target_item_latents_noised.clone()
                    first_target_noises = target_noises.clone()
                    first_target_timesteps = target_timesteps.clone()
                    kl_num = self.config.training.mimic_latent_edit_kl_num
                elif i <= kl_num:
                    target_item_latents_noised = first_target_item_latents_noised[:target_item_latent.shape[0]]
                    target_noises = first_target_noises[:target_item_latent.shape[0]].clone()
                    target_timesteps = first_target_timesteps[:target_item_latent.shape[0]].clone()

            sample_latent_noised = torch.cat([ref_item_latents_noised, target_item_latents_noised], dim=0)
                        
            latents_noised.append(sample_latent_noised)
            noises.append(ref_noise)
            noises.append(target_noises)
            timesteps.append(ref_timesteps)
            timesteps.append(target_timesteps)  # target item
            target_seqlens.append(target_item_seqlens)

        pt, ph, pw = self.config.dit.model.patch_size
        seqlens_patchify = torch.tensor(
            [l / (ph * pw) for l in seqlens], dtype=torch.long, device=get_device()
        )
        seqlens = torch.tensor(seqlens, dtype=torch.long, device=get_device())
        target_seqlens = torch.tensor(target_seqlens, dtype=torch.long, device=get_device())
        item_latents_shapes = torch.tensor(
            item_latents_shapes, dtype=torch.long, device=get_device()
        )

        timesteps = torch.cat(timesteps, dim=0)
        num_items = torch.tensor(num_items, dtype=torch.long, device=get_device())
        sample_task_ids = torch.tensor(sample_task_ids, dtype=torch.long, device=get_device())
        gt_sense_text_token_start_idx = torch.tensor(gt_sense_text_token_start_idx, dtype=torch.long, device=get_device())
        gt_sense_text_token_end_idx = torch.tensor(gt_sense_text_token_end_idx, dtype=torch.long, device=get_device())

        latents = torch.cat(latents, dim=0)  # all concatenated [total_len, c]
        latents_noised = torch.cat(latents_noised, dim=0)  # all concatenated [total_len, c]

        fps = torch.tensor([sample.get("fps", -1) for sample in batch], device=get_device())

        text_embeds, text_lens = na.flatten(all_text_embeddings)
        noises, _ = na.flatten(noises)
        return {
            "latents": latents,  # all flatten
            "item_latents_shapes": item_latents_shapes,  # Tensor, shape=(num_items, 3)
            "latents_noised": latents_noised,  # flatten
            "noises": noises, # all item flatten
            "num_items": num_items,
            "sample_task_ids": sample_task_ids,
            "gt_sense_text_token_start_idx": gt_sense_text_token_start_idx,
            "gt_sense_text_token_end_idx": gt_sense_text_token_end_idx,
            "timesteps": timesteps,  # item timesteps, 1d size=[total_items]
            "text_embeds": text_embeds,  # List, length=total_itmes -> torch.Tensor
            "text_lens": text_lens,
            "uttid": torch.ByteTensor(
                bytearray(",".join([sample.get("uttid", "") for sample in batch]), "utf-8")
            ).to(device=get_device(), non_blocking=True),
            "shard": torch.ByteTensor(
                bytearray(
                    ",".join(
                        [
                            sample["dataset_state"].shard
                            for sample in batch
                            if "dataset_state" in sample
                        ]
                    ),
                    "utf-8",
                )
            ).to(device=get_device(), non_blocking=True),
            "fps": fps,
            "seq_lens_patchify": seqlens_patchify,  # per-sample seqlens patchify
            "seq_lens": seqlens,
            "target_seqlens": target_seqlens,  # per-sample target item length
            "use_mimic_latent_edit_loss": use_mimic_latent_edit_loss,
            "gt_edit_mask_lst": gt_edit_mask,
            "gt_sense_contour_mask_lst": gt_sense_contour_mask,
        }
    
    def random_crop_video(self, video: np.ndarray, min_ratio: float = 0.3, max_ratio: float = 0.5) -> np.ndarray:
        if video.ndim == 4 and video.shape[0] == 3:  
            video = np.transpose(video, (1, 2, 3, 0))
        T, H, W, C = video.shape
        crop_modes = [
            'random', 'fixed_width', 'fixed_height', 'fixed_width_left', 'fixed_width_right', 'fixed_height_top', 
            'fixed_height_bottom','cen_random', 'cen_fixed_width', 'cen_fixed_height', 
            "none", "moving_random_rectangle", "fixed_random_rectangle", "recon", "random_df", "random_df0" 
        ]
        weights = [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 11, 1, 15, 0, 0, 0] 
        crop_mode = random.choices(crop_modes, weights=weights, k=1)[0]
        if crop_mode == "random_df0" and len(self.ori_mask_cache) == 0:
            crop_mode = "fixed_random_rectangle"
        black_background = np.zeros_like(video)
        if crop_mode == 'random':
            min_ratio = max(0.1, min(1.0, min_ratio))
            max_ratio = max(min_ratio, min(1.0, max_ratio))
            crop_h_ratio = random.uniform(min_ratio, max_ratio)
            crop_h = int(H * crop_h_ratio)
            crop_w_ratio = random.uniform(min_ratio, max_ratio)
            crop_w = int(W * crop_w_ratio)

            max_top = H - crop_h
            max_left = W - crop_w
            if max_top < 0 or max_left < 0:
                return video
            top = random.randint(0, max_top)
            left = random.randint(0, max_left)
            bottom = top + crop_h
            right = left + crop_w
            black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
            cropped_video = black_background
        elif crop_mode == 'fixed_width':
            crop_w_ratio = random.uniform(1/6, 1/5)
            crop_w = int(W * crop_w_ratio)
            available_space = W - crop_w
            center_start = available_space // 2
            region_size = available_space // 3
            region_size = max(1, region_size)
            min_left = max(0, center_start - region_size // 2)
            max_left = min(available_space, center_start + region_size // 2)

            if min_left >= max_left:
                left = center_start
            else:
                left = random.randint(min_left, max_left)
            right = left + crop_w
            top = 0
            bottom = H
            black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
            cropped_video = black_background

        elif crop_mode == 'fixed_height':
            crop_h_ratio = random.uniform(1/6, 1/5)
            crop_h = int(H * crop_h_ratio)
            available_space = H - crop_h
            center_start = available_space // 2
            region_size = available_space // 3
            region_size = max(1, region_size)
            min_top = max(0, center_start - region_size // 2)
            max_top = min(available_space, center_start + region_size // 2)

            if min_top >= max_top:
                top = center_start
            else:
                top = random.randint(min_top, max_top)
            bottom = top + crop_h
            left = 0
            right = W
            black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
            cropped_video = black_background

        elif crop_mode == 'fixed_width_left':
            crop_w_ratio = random.uniform(1/6, 1/5)
            crop_w = int(W * crop_w_ratio)
            left = 0
            right = crop_w
            top = 0
            bottom = H
            black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
            cropped_video = black_background

        elif crop_mode == 'fixed_width_right':
            crop_w_ratio = random.uniform(1/6, 1/5)
            crop_w = int(W * crop_w_ratio)
            left = W - crop_w
            right = W
            top = 0
            bottom = H
            black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
            cropped_video = black_background

        elif crop_mode == 'fixed_height_top':
            crop_h_ratio = random.uniform(1/6, 1/5)
            crop_h = int(H * crop_h_ratio)
            top = 0
            bottom = crop_h
            left = 0
            right = W
            black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
            cropped_video = black_background

        elif crop_mode == 'fixed_height_bottom':
            crop_h_ratio = random.uniform(1/6, 1/5)
            crop_h = int(H * crop_h_ratio)
            top = H - crop_h
            bottom = H
            left = 0
            right = W
            black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
            cropped_video = black_background

        elif crop_mode == 'cen_random':
            min_ratio = max(0.1, min(1.0, min_ratio))
            max_ratio = max(min_ratio, min(1.0, max_ratio))
            crop_h_ratio = random.uniform(min_ratio, max_ratio)
            crop_h = int(H * crop_h_ratio)
            crop_w_ratio = random.uniform(min_ratio, max_ratio)
            crop_w = int(W * crop_w_ratio)
            crop_h = max(2, crop_h)
            crop_w = max(2, crop_w)
            top = (H - crop_h) // 2
            left = (W - crop_w) // 2
            bottom = top + crop_h
            right = left + crop_w
            black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
            cropped_video = black_background
        elif crop_mode == 'cen_fixed_width':
            crop_w_ratio = random.uniform(1/6, 1/5)
            crop_w = int(W * crop_w_ratio)
            left = (W - crop_w) // 2
            right = left + crop_w
            top = 0
            bottom = H
            black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
            cropped_video = black_background
        elif crop_mode == 'cen_fixed_height':
            crop_h_ratio = random.uniform(1/6, 1/5)
            crop_h = int(H * crop_h_ratio)
            top = (H - crop_h) // 2
            bottom = top + crop_h
            left = 0
            right = W
            black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
            cropped_video = black_background
        elif crop_mode == "none":
            cropped_video = black_background
        elif crop_mode == "moving_random_rectangle":
            result_video = video.copy()  
            width_len = random.randint(int(0.3 * W), int(0.5 * W))
            height_len = random.randint(int(0.3 * H), int(0.5 * H))
            enter_from_outside = random.random() < 0.1
            if enter_from_outside:
                direction = random.randint(0, 3)
                if direction == 0:  
                    start_x = -width_len
                    start_y = random.randint(0, H - height_len)
                    speed_x = random.uniform(W / T * 0.5, W / T * 1.5)  
                    speed_y = random.uniform(-H / T * 0.5, H / T * 0.5)  
                elif direction == 1:  
                    start_x = W
                    start_y = random.randint(0, H - height_len)
                    speed_x = random.uniform(-W / T * 1.5, -W / T * 0.5) 
                    speed_y = random.uniform(-H / T * 0.5, H / T * 0.5)
                elif direction == 2:  
                    start_x = random.randint(0, W - width_len)
                    start_y = -height_len
                    speed_x = random.uniform(-W / T * 0.5, W / T * 0.5)
                    speed_y = random.uniform(H / T * 0.5, H / T * 1.5)  
                else:  
                    start_x = random.randint(0, W - width_len)
                    start_y = H
                    speed_x = random.uniform(-W / T * 0.5, W / T * 0.5)
                    speed_y = random.uniform(-H / T * 1.5, -H / T * 0.5) 
            else:
                speed_x = random.uniform(-W / T * 1.5, W / T * 1.5)
                speed_y = random.uniform(-H / T * 1.5, H / T * 1.5)
                start_x = random.randint(0, W - width_len)
                start_y = random.randint(0, H - height_len)
            
            for frame_idx in range(T):
                current_x = int(start_x + frame_idx * speed_x)
                current_y = int(start_y + frame_idx * speed_y)
                img_x1 = max(0, current_x)
                img_y1 = max(0, current_y)
                img_x2 = min(W, current_x + width_len)
                img_y2 = min(H, current_y + height_len)
                if img_x1 < img_x2 and img_y1 < img_y2:
                    block_x1 = img_x1 - current_x
                    block_y1 = img_y1 - current_y
                    block_x2 = block_x1 + (img_x2 - img_x1)
                    block_y2 = block_y1 + (img_y2 - img_y1)
                    result_video[frame_idx, img_y1:img_y2, img_x1:img_x2, :] = 0
            cropped_video = result_video
        elif crop_mode == "fixed_random_rectangle":
            result_video = video.copy()
            min_block_ratio = 0.3 
            max_block_ratio = 0.6
            block_width_ratio = random.uniform(min_block_ratio, max_block_ratio)
            block_height_ratio = random.uniform(min_block_ratio, max_block_ratio)
            block_width = max(10, int(W * block_width_ratio))
            block_height = max(10, int(H * block_height_ratio))
            max_left = W - block_width
            max_top = H - block_height

            if max_left > 0 and max_top > 0:
                on_border = random.random() < 0.1
                if on_border:
                    border_position = random.choice(['top', 'bottom', 'left', 'right'])
                    if border_position == 'top':
                        top = 0
                        left = random.randint(0, max_left)
                    elif border_position == 'bottom':
                        top = H - block_height
                        left = random.randint(0, max_left)
                    elif border_position == 'left':
                        left = 0
                        top = random.randint(0, max_top)
                    else:  # 'right'
                        left = W - block_width
                        top = random.randint(0, max_top)
                else:
                    left = random.randint(0, max_left)
                    top = random.randint(0, max_top)
                right = min(left + block_width, W)
                bottom = min(top + block_height, H)
                for frame_idx in range(T):
                    result_video[frame_idx, top:bottom, left:right, :] = 0
            cropped_video = result_video
            
        elif crop_mode == "recon":
            cropped_video = video.copy()
        
        elif crop_mode == "random_df0":
            result_video = video.copy()
            ori_mask = random.choice(self.ori_mask_cache)
            C_m, F_m, H_m, W_m = ori_mask.shape
            ori_mask_reshape = torch.nn.functional.interpolate(ori_mask.unsqueeze(0), size=(T, H, W), mode='trilinear', align_corners=False).squeeze(0)
            ori_mask_reshape_b = torch.zeros_like(ori_mask_reshape)
            ori_mask_reshape_b[ori_mask_reshape > 0] = 1
            ori_mask_reshape_b = ori_mask_reshape_b.numpy().transpose(1, 2, 3, 0)
            cropped_video = result_video * (1 - ori_mask_reshape_b) + black_background * ori_mask_reshape_b

        elif crop_mode == "random_df":
           
            result_video = video.copy()
            
            target_area_ratio = random.uniform(0.5, 0.8)
            deform_type = random.choice(["stretch_global"])
            
            min_stretch_x = random.uniform(0.1, 0.3)
            max_stretch_x = random.uniform(3.0, 4.0)
            min_stretch_y = random.uniform(0.1, 0.3)
            max_stretch_y = random.uniform(3.0, 4.0)
            stretch_x_seq = []
            stretch_y_seq = []
            num_segments = random.randint(2, 10)
            segment_frames = self._distribute(T, num_segments)
            
            segment_stretch_x = []
            segment_stretch_y = []
            for i in range(num_segments):
                stretch_x = random.uniform(min_stretch_x, max_stretch_x)
                stretch_y = random.uniform(min_stretch_y, max_stretch_y)
                segment_stretch_x.append(stretch_x)
                segment_stretch_y.append(stretch_y)
            
            current_stretch_x = 1.0
            current_stretch_y = 1.0
            for seg_idx in range(num_segments):
                frames_in_segment = segment_frames[seg_idx]
                target_stretch_x = segment_stretch_x[seg_idx]
                target_stretch_y = segment_stretch_y[seg_idx]
                
                for frame_idx in range(frames_in_segment):
                    progress = (frame_idx + 1) / frames_in_segment
                    stretch_x = current_stretch_x + progress * (target_stretch_x - current_stretch_x)
                    stretch_y = current_stretch_y + progress * (target_stretch_y - current_stretch_y)
                    
                    stretch_x_seq.append(stretch_x)
                    stretch_y_seq.append(stretch_y)
                
                current_stretch_x = target_stretch_x
                current_stretch_y = target_stretch_y
            def generate_random_polygon(target_area_ratio, H, W):
                num_vertices = random.randint(5, 16)
                angles = np.linspace(0, 2*np.pi, num_vertices, endpoint=False)
                np.random.shuffle(angles)
                radii = np.random.uniform(0.3, 1.0, num_vertices)
                
                vertices = []
                for i in range(num_vertices):
                    angle = angles[i]
                    radius = radii[i]
                    x = radius * np.cos(angle)
                    y = radius * np.sin(angle)
                    vertices.append([x, y])
                
                vertices_array = np.array(vertices, dtype=np.float32)
                
                hull = cv2.convexHull(vertices_array)
                
                polygon = hull.reshape(-1, 2)
                
                if random.random() < 0.5:
                    polygon = self._make_polygon_concave(polygon)
                
                polygon_area = cv2.contourArea(polygon)
                
                target_area = target_area_ratio * H * W
                
                if polygon_area > 0:
                    scale_factor = np.sqrt(target_area / polygon_area) * 0.8
                    center = np.mean(polygon, axis=0)
                    polygon = (polygon - center) * scale_factor + center
                
                return polygon
            
            base_polygon = generate_random_polygon(target_area_ratio, H, W)
            
            base_polygon = self._smooth_polygon(base_polygon)
            
            polygon_center = np.mean(base_polygon, axis=0)
            
            start_x = random.uniform(0, W)
            start_y = random.uniform(0, H)
            
            offset_x = start_x - polygon_center[0]
            offset_y = start_y - polygon_center[1]
            
            base_polygon[:, 0] += offset_x
            base_polygon[:, 1] += offset_y
            
            control_points = []
            for _ in range(random.randint(1, 3)):  
                cx = random.uniform(0, W)
                cy = random.uniform(0, H)
                control_points.append((cx, cy))
            
            end_x = random.uniform(0, W)
            end_y = random.uniform(0, H)
            
            occlusion_changes = []
            current_frame = 0
            current_state = "normal"  # normal, added, reduced
            
            while current_frame < T:
                frames_to_next = random.randint(3, 10)
                current_frame += frames_to_next
                
                if current_frame >= T:
                    break
                    
                if current_state == "normal":
                    change_type = random.choice(["add", "reduce"])
                    occlusion_changes.append((current_frame, change_type))
                    current_state = "added" if change_type == "add" else "reduced"
                elif current_state == "added":
                    occlusion_changes.append((current_frame, "reduce"))
                    current_state = "reduced"
                else:  # reduced
                    occlusion_changes.append((current_frame, "add"))
                    current_state = "added"
            
            for frame_idx in range(T):
                t = frame_idx / T
                
                if len(control_points) == 1:
                    cx, cy = control_points[0]
                    current_x = (1-t)**2 * start_x + 2*(1-t)*t * cx + t**2 * end_x
                    current_y = (1-t)**2 * start_y + 2*(1-t)*t * cy + t**2 * end_y
                elif len(control_points) == 2:
                    cx1, cy1 = control_points[0]
                    cx2, cy2 = control_points[1]
                    current_x = (1-t)**3 * start_x + 3*(1-t)**2*t * cx1 + 3*(1-t)*t**2 * cx2 + t**3 * end_x
                    current_y = (1-t)**3 * start_y + 3*(1-t)**2*t * cy1 + 3*(1-t)*t**2 * cy2 + t**3 * end_y
                else:
                    current_x = start_x + t * (end_x - start_x)
                    current_y = start_y + t * (end_y - start_y)
                
                if frame_idx < len(stretch_x_seq):
                    current_stretch_x = stretch_x_seq[frame_idx]
                    current_stretch_y = stretch_y_seq[frame_idx]
                else:
                    current_stretch_x = 1.0
                    current_stretch_y = 1.0
                
                current_polygon = base_polygon.copy()
                
                center_x = np.mean(current_polygon[:, 0])
                center_y = np.mean(current_polygon[:, 1])
                
                current_polygon[:, 0] = center_x + (current_polygon[:, 0] - center_x) * current_stretch_x
                current_polygon[:, 1] = center_y + (current_polygon[:, 1] - center_y) * current_stretch_y
                
                current_center_x = np.mean(current_polygon[:, 0])
                current_center_y = np.mean(current_polygon[:, 1])
                
                move_x = current_x - current_center_x
                move_y = current_y - current_center_y
                
                current_polygon[:, 0] += move_x
                current_polygon[:, 1] += move_y
                
                current_polygon = np.clip(current_polygon, -W*0.5, W*1.5)
                mask = np.zeros((H, W), dtype=np.uint8)
                
                int_polygon = current_polygon.reshape((-1, 1, 2)).astype(np.int32)
                if len(int_polygon) >= 3:
                    cv2.fillPoly(mask, [int_polygon], 255)
                for change_frame, change_type in occlusion_changes:
                    if frame_idx == change_frame:
                        if change_type == "add":
                            mask = self._add_random_occlusion(mask, current_polygon, frame_idx, H, W)
                        else:  # reduce
                            mask = self._reduce_random_occlusion(mask, current_polygon, frame_idx, H, W)
                        break  
                kernel = np.ones((3, 3), np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                
                mask = cv2.GaussianBlur(mask, (5, 5), 1)
            
                _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            
                if np.sum(mask) == 0:
                    continue
                mask_bool = mask > 127
                for c in range(C):
                    result_video[frame_idx, :, :, c][mask_bool] = 0
            
            cropped_video = result_video
            
        cropped_video = np.transpose(cropped_video, (3, 0, 1, 2))
        return cropped_video, crop_mode

    def _add_random_occlusion(self, base_mask, polygon, frame_idx, H, W):
        if len(polygon) < 3:
            return base_mask
        edge_point_idx = random.randint(0, len(polygon)-1)
        edge_point = polygon[edge_point_idx]
       
        prev_idx = (edge_point_idx - 1) % len(polygon)
        next_idx = (edge_point_idx + 1) % len(polygon)
        
        prev_point = polygon[prev_idx]
        next_point = polygon[next_idx]
        
        edge_dir1 = edge_point - prev_point
        edge_dir2 = next_point - edge_point
        
        if np.linalg.norm(edge_dir1) > 0 and np.linalg.norm(edge_dir2) > 0:
            avg_dir = (edge_dir1 / np.linalg.norm(edge_dir1) + 
                    edge_dir2 / np.linalg.norm(edge_dir2)) / 2
        elif np.linalg.norm(edge_dir1) > 0:
            avg_dir = edge_dir1 / np.linalg.norm(edge_dir1)
        else:
            avg_dir = edge_dir2 / np.linalg.norm(edge_dir2)
        
        normal = np.array([-avg_dir[1], avg_dir[0]])
        normal = normal / np.linalg.norm(normal) if np.linalg.norm(normal) > 0 else np.array([1, 0])
        
        shape_type = random.choice(["circle", "triangle", "square", "blob"])
        
        if shape_type == "circle":
            radius = random.uniform(0.05, 0.15) * min(H, W)
            center = edge_point + normal * radius * 0.5
            
            circle_mask = np.zeros((H, W), dtype=np.uint8)
            cv2.circle(circle_mask, (int(center[0]), int(center[1])), int(radius), 255, -1)
            
        elif shape_type == "triangle":
            size = random.uniform(0.08, 0.2) * min(H, W)
            center = edge_point + normal * size * 0.3
            angle = np.arctan2(normal[1], normal[0])
            points = []
            
            for i in range(3):
                angle_i = angle + i * 2 * np.pi / 3
                x = center[0] + size * np.cos(angle_i)
                y = center[1] + size * np.sin(angle_i)
                points.append([x, y])
            
            points = np.array(points, dtype=np.int32)
            triangle_mask = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(triangle_mask, [points], 255)
            
        elif shape_type == "square":
            size = random.uniform(0.08, 0.18) * min(H, W)
            center = edge_point + normal * size * 0.3
    
            half_size = size / 2
            angle = np.arctan2(normal[1], normal[0])
            
            points = []
            for i in range(4):
                angle_i = angle + i * np.pi / 2
                x = center[0] + half_size * np.cos(angle_i)
                y = center[1] + half_size * np.sin(angle_i)
                points.append([x, y])
            
            points = np.array(points, dtype=np.int32)
            
            square_mask = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(square_mask, [points], 255)
            
        else:  # blob
            size = random.uniform(0.1, 0.25) * min(H, W)
            center = edge_point + normal * size * 0.2
            
            num_points = random.randint(5, 8)
            angles = np.linspace(0, 2*np.pi, num_points, endpoint=False)
            radii = np.random.uniform(0.5, 1.0, num_points) * size
            
            points = []
            for i in range(num_points):
                x = center[0] + radii[i] * np.cos(angles[i])
                y = center[1] + radii[i] * np.sin(angles[i])
                points.append([x, y])
            
            points = np.array(points, dtype=np.int32)
            
            hull = cv2.convexHull(points)
            
            blob_mask = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(blob_mask, [hull], 255)
        
        if shape_type == "circle":
            added_mask = circle_mask
        elif shape_type == "triangle":
            added_mask = triangle_mask
        elif shape_type == "square":
            added_mask = square_mask
        else:
            added_mask = blob_mask
        
        kernel = np.ones((5, 5), np.uint8)
        dilated_base = cv2.dilate(base_mask, kernel, iterations=1)
        dilated_added = cv2.dilate(added_mask, kernel, iterations=1)
        
        combined_mask = cv2.bitwise_or(base_mask, dilated_added)
        
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        
        return combined_mask

    def _reduce_random_occlusion(self, base_mask, polygon, frame_idx, H, W):
        if len(polygon) < 3:
            return base_mask
        
        min_x, min_y = np.min(polygon, axis=0)
        max_x, max_y = np.max(polygon, axis=0)
        
        internal_point = None
        for _ in range(100):
            x = random.uniform(min_x, max_x)
            y = random.uniform(min_y, max_y)
            
            point_inside = cv2.pointPolygonTest(polygon.reshape(-1, 1, 2).astype(np.float32), 
                                            (x, y), False) > 0
            
            if point_inside:
                internal_point = (x, y)
                break
        
        if internal_point is None:
            internal_point = (np.mean(polygon[:, 0]), np.mean(polygon[:, 1]))
        
        shape_type = random.choice(["circle", "square", "triangle"])
        size = random.uniform(0.1, 0.3) * min(H, W)
        
        reduced_mask = np.zeros((H, W), dtype=np.uint8)
        
        if shape_type == "circle":
            radius = size / 2
            cv2.circle(reduced_mask, (int(internal_point[0]), int(internal_point[1])), 
                    int(radius), 255, -1)
            
        elif shape_type == "square":
            half_size = size / 2
            x1 = int(internal_point[0] - half_size)
            y1 = int(internal_point[1] - half_size)
            x2 = int(internal_point[0] + half_size)
            y2 = int(internal_point[1] + half_size)
            cv2.rectangle(reduced_mask, (x1, y1), (x2, y2), 255, -1)
            
        else:  # triangle

            angle = random.uniform(0, 2*np.pi)
            points = []
            
            for i in range(3):
                angle_i = angle + i * 2 * np.pi / 3
                x = internal_point[0] + size * np.cos(angle_i)
                y = internal_point[1] + size * np.sin(angle_i)
                points.append([x, y])
            
            points = np.array(points, dtype=np.int32)
            cv2.fillPoly(reduced_mask, [points], 255)
        
        kernel = np.ones((3, 3), np.uint8)
        dilated_reduced = cv2.dilate(reduced_mask, kernel, iterations=1)
        
        result_mask = cv2.subtract(base_mask, dilated_reduced)
        
        result_mask = cv2.morphologyEx(result_mask, cv2.MORPH_CLOSE, kernel)
        if np.sum(result_mask) == 0:
            return base_mask
        
        return result_mask

    def _distribute(self, total_frames, num_segments):
        base_frames = total_frames // num_segments
        remainder = total_frames % num_segments
        
        frames_per_segment = [base_frames] * num_segments
        for i in range(remainder):
            frames_per_segment[i] += 1
        
        random.shuffle(frames_per_segment)
        return frames_per_segment

    def _make_polygon_concave(self, polygon):
        if len(polygon) < 4:
            return polygon
        
        idx = random.randint(0, len(polygon)-1)
        
        prev_idx = (idx - 1) % len(polygon)
        next_idx = (idx + 1) % len(polygon)
        
        prev_vertex = polygon[prev_idx]
        current_vertex = polygon[idx]
        next_vertex = polygon[next_idx]
        
        dir1 = current_vertex - prev_vertex
        dir2 = next_vertex - current_vertex
        
        if np.linalg.norm(dir1) > 0 and np.linalg.norm(dir2) > 0:
            dir1_normalized = dir1 / np.linalg.norm(dir1)
            dir2_normalized = dir2 / np.linalg.norm(dir2)
            
            push_dir = -(dir1_normalized + dir2_normalized)
            push_dir_normalized = push_dir / np.linalg.norm(push_dir) if np.linalg.norm(push_dir) > 0 else np.array([0, 0])
            
            push_distance = random.uniform(0.1, 0.3) * np.linalg.norm(dir1)
            polygon[idx] = current_vertex + push_dir_normalized * push_distance
        
        return polygon

    def _smooth_polygon(self, polygon, iterations=2):
        if len(polygon) < 3:
            return polygon
        
        for _ in range(iterations):
            smoothed = []
            n = len(polygon)
            
            for i in range(n):
                prev = polygon[(i-1) % n]
                curr = polygon[i]
                next_v = polygon[(i+1) % n]
                
                smoothed_x = (prev[0] + curr[0] + next_v[0]) / 3
                smoothed_y = (prev[1] + curr[1] + next_v[1]) / 3
                
                smoothed.append([smoothed_x, smoothed_y])
            
            polygon = np.array(smoothed)
        
        return polygon
                    

    def add_latent_mask(self, latent, task, mask_ratio, min_max_movement, min_max_patch_size, min_max_sub_rect):
        F, H, W, C = latent.shape
        if task == "patch":
            patch_size = random.choice([4, 8, 16])
            mask_ratio = random.uniform(mask_ratio[0], mask_ratio[1])
            grid_h = H // patch_size
            grid_w = W // patch_size
            block_mask = torch.rand(grid_h, grid_w) < mask_ratio
            spatial_mask = torch.zeros(1, H, W, 1)
            for i in range(grid_h):
                for j in range(grid_w):
                    if block_mask[i, j]:
                        start_h = i * patch_size
                        end_h = min((i + 1) * patch_size, H)
                        start_w = j * patch_size
                        end_w = min((j + 1) * patch_size, W)
                        for y in range(start_h, end_h):
                            for x in range(start_w, end_w):
                                spatial_mask[:, y, x, :] = 1
            mask = spatial_mask.expand(F, H, W, C).clone()
        elif task == "frame_patch":
            patch_size = random.choice([4, 8, 16])
            mask_ratio = random.uniform(mask_ratio[0], mask_ratio[1])
            grid_h = H // patch_size
            grid_w = W // patch_size
            spatial_mask = torch.zeros(F, H, W, 1)
            for f in range(F):
                block_mask = torch.rand(grid_h, grid_w) < mask_ratio
                for i in range(grid_h):
                    for j in range(grid_w):
                        if block_mask[i, j]:
                            start_h = i * patch_size
                            end_h = min((i + 1) * patch_size, H)
                            start_w = j * patch_size
                            end_w = min((j + 1) * patch_size, W)
                            for y in range(start_h, end_h):
                                for x in range(start_w, end_w):
                                    spatial_mask[f, y, x, :] = 1
            mask = spatial_mask.expand(F, H, W, C).clone()
        elif task == "moving_patch":
            min_movement, max_movement = min_max_movement[0], min_max_movement[1]
            min_patch_size = min_max_patch_size[0] if H > min_max_patch_size[0] and W > min_max_patch_size[0] else min(H, W) // 2
            max_patch_size = min_max_patch_size[1] if H > min_max_patch_size[1] and W > min_max_patch_size[1] else min(H, W) // 2
            if min_patch_size > max_patch_size:
                min_patch_size, max_patch_size = max_patch_size, min_patch_size
            min_sub_rects, max_sub_rects = min_max_sub_rect[0], min_max_sub_rect[1]
            mask = torch.zeros(F, H, W, 1)
            main_size = random.randint(min_patch_size, max_patch_size)
            start_x = random.randint(0, W - main_size - 1)
            start_y = random.randint(0, H - main_size - 1)
            num_sub_rects = random.randint(min_sub_rects, max_sub_rects)
            sub_rects = []
            main_rect = {
                'x': start_x,
                'y': start_y,
                'width': main_size,
                'height': main_size
            }
            sub_rects.append(main_rect)
            for _ in range(num_sub_rects - 1):
                offset_x = random.randint(-main_size // 2, main_size // 2)
                offset_y = random.randint(-main_size // 2, main_size // 2)
                sub_width = random.randint(min_patch_size, main_size)
                sub_height = random.randint(min_patch_size, main_size)
                sub_x = max(0, min(W - sub_width, start_x + offset_x))
                sub_y = max(0, min(H - sub_height, start_y + offset_y))
                sub_rect = {
                    'x': sub_x,
                    'y': sub_y,
                    'width': sub_width,
                    'height': sub_height
                }
                sub_rects.append(sub_rect)
            for rect in sub_rects:
                for y in range(rect['y'], rect['y'] + rect['height']):
                    for x in range(rect['x'], rect['x'] + rect['width']):
                        mask[0, y, x, 0] = 1
            current_x, current_y = start_x, start_y
            for f in range(1, F):
                dx = random.randint(min_movement, max_movement) if random.random() < 0.5 else -random.randint(min_movement, max_movement)
                dy = random.randint(min_movement, max_movement) if random.random() < 0.5 else -random.randint(min_movement, max_movement)
                current_x = max(0, min(W - main_size, current_x + dx))
                current_y = max(0, min(H - main_size, current_y + dy))
                offset_x = current_x - start_x
                offset_y = current_y - start_y
                for rect in sub_rects:
                    new_x = max(0, min(W - rect['width'], rect['x'] + offset_x))
                    new_y = max(0, min(H - rect['height'], rect['y'] + offset_y))
                    for y in range(new_y, new_y + rect['height']):
                        for x in range(new_x, new_x + rect['width']):
                            mask[f, y, x, 0] = 1
            for f in range(F):
                x_min, x_max, y_min, y_max = self.calculate_boundaries(mask[f], H, W)
                x_min = max(0, x_min * 2 // 3)
                x_max = min(W - 1, x_max + (W - x_max - 1) // 3)
                y_min = max(0, y_min * 2 // 3)
                y_max = min(H - 1, y_max + (H - y_max - 1) // 3)
                mask[f, :y_min, :, :] = 1      
                mask[f, y_max + 1:, :, :] = 1    
                mask[f, :, :x_min, :] = 1      
                mask[f, :, x_max + 1:, :] = 1    
            mask = mask.expand(F, H, W, C).clone()
        return mask

    def calculate_boundaries(self, mask_frame, H, W):
        nonzero_coords = torch.nonzero(mask_frame.squeeze())
        if nonzero_coords.numel() == 0:
            return 0, W-1, 0, H-1 
        y_min = nonzero_coords[:, 0].min().item()
        y_max = nonzero_coords[:, 0].max().item()
        x_min = nonzero_coords[:, 1].min().item()
        x_max = nonzero_coords[:, 1].max().item()
        return x_min, x_max, y_min, y_max

    def edit_training_step(
        self,
        step: int,
        *,
        # item_latents: List[Tensor],
        latents: Tensor,
        # latents_shapes: List[Tensor],
        item_latents_shapes: Tensor,
        latents_noised: Tensor,
        noises: Tensor,
        num_items: Tensor,
        sample_task_ids: Tensor,
        gt_sense_text_token_start_idx: Tensor,
        gt_sense_text_token_end_idx: Tensor,
        timesteps: Tensor,
        text_embeds: Tensor,
        text_lens: Tensor,
        seq_lens_patchify: Tensor,
        seq_lens: Tensor,
        target_seqlens: Tensor,
        use_mimic_latent_edit_loss: bool, 
        gt_edit_mask_lst: List[Tensor],
        gt_sense_contour_mask_lst: List[Tensor],
        **kwargs,
    ):
        text_embeds = na.unflatten(text_embeds, text_lens)
        latents_shapes = na.unflatten(item_latents_shapes, num_items.unsqueeze(-1))
        item_seqlens = item_latents_shapes.prod(-1)

        latents_noised_item_unflatten = na.unflatten(latents_noised, item_latents_shapes)
        latents_noised_item_unflatten = [
            rearrange(t, "t h w c -> c t h w") for t in latents_noised_item_unflatten
        ]


        sense_text_cross_attn_map_lst = None

        with amp.autocast(dtype=torch.bfloat16):
            pred, sense_text_cross_attn_map_lst = self.dit(
                x=latents_noised_item_unflatten,
                t=timesteps,
                context=text_embeds,
                sample_seqlens=seq_lens_patchify,
                num_items=num_items,
                sample_task_ids=sample_task_ids,
                gt_sense_text_token_start_idx=gt_sense_text_token_start_idx,
                gt_sense_text_token_end_idx=gt_sense_text_token_end_idx,
            )

        pred = [rearrange(t, "c t h w -> t h w c") for t in pred]
        pred, _ = na.flatten(pred)

        sense_text_cross_attn_map_tar_lst = []
        if sense_text_cross_attn_map_lst is not None:
            cur_num_item_sum = 0
            for num_item in num_items:
                sense_text_cross_attn_map_tar_lst.append(sense_text_cross_attn_map_lst[cur_num_item_sum + num_item - 1])
                cur_num_item_sum += num_item
            
        # convert
        # take the output at the target positions
        noises = na.unflatten(noises, seq_lens.unsqueeze(-1))  # by sample

        target_preds = []
        target_latents_noised = []
        target_noises = []

        target_latents = []
        target_latents_shape = []  # each element shape=(3,)
        cum_seqlens = F.pad(torch.cumsum(seq_lens, dim=0), (1, 0)).int()

        for i in range(len(target_seqlens)):
            # for each sample
            start = cum_seqlens[i]
            end = cum_seqlens[i + 1]
            target_seqlen = target_seqlens[i]

            target_preds.append(pred[start:end][-target_seqlen:])
            target_latents_noised.append(latents_noised[start:end][-target_seqlen:])
            target_noises.append(noises[i][-target_seqlen:])

            target_latents.append(latents[start:end][-target_seqlen:])
            target_latents_shape.append(latents_shapes[i][-1])  # the last shot is the target

        target_latents_shape = torch.stack(target_latents_shape, dim=0)  # (num_items, 3)

        target_latents_noised = torch.cat(target_latents_noised, dim=0)
        target_noises = torch.cat(target_noises, dim=0)
        target_latents = torch.cat(target_latents, dim=0)

        target_item_ind = torch.cumsum(num_items, dim=0).int() - 1
        target_timesteps = timesteps[target_item_ind]
        timesteps_repeated = target_timesteps.repeat_interleave(target_seqlens)

        target_preds = torch.cat(target_preds, dim=0)
        target_latents_pred, noises_pred = self.schedule.convert_from_pred(
            pred=target_preds,  # model output
            pred_type=self.sampler.prediction_type,
            x_t=target_latents_noised,  # noised latent
            t=timesteps_repeated,  # same shape as the flattened pred
        )

        mimic_latent_edit_kl_loss = 0.0
        mimic_latent_edit_jskl_loss = 0.0
        mimic_latent_edit_hellinger_loss = 0.0
        mimic_latent_edit_kl_loss_weight = self.config.training.get("mimic_latent_edit_kl_loss_weight", 0.1)
        mimic_latent_edit_jskl_loss_weight = self.config.training.get("mimic_latent_edit_jskl_loss_weight", 0.1)
        mimic_latent_edit_hellinger_loss_weight = self.config.training.get("mimic_latent_edit_hellinger_loss_weight", 0.01)
        if use_mimic_latent_edit_loss:
            latents_pred_unflatten = na.unflatten(target_latents_pred, target_latents_shape)
            video_edit_tar = latents_pred_unflatten[0]
            # kl_num = min(len(latents_noised_item_unflatten) - 1, video_edit_tar.shape[0])
            kl_num = self.config.training.mimic_latent_edit_kl_num
            image_edit_tar = latents_pred_unflatten[1:kl_num+1]
            image_edit_tar_concat = torch.cat(image_edit_tar, dim=0)
            image_edit_tar_concat_view = image_edit_tar_concat.view(
                kl_num, -1
            )
            if kl_num == 1:
                video_edit_tar_view = video_edit_tar[:1].view(
                    kl_num, -1
                )
            else:
                video_random_indices = torch.linspace(0, video_edit_tar.size(0)-1, kl_num).long()
                video_edit_tar_view = video_edit_tar[video_random_indices].view(
                    kl_num, -1
                )

            if self.config.training.use_latent_edit_mse_loss:
                mimic_latent_edit_kl_loss = F.mse_loss(
                    input=video_edit_tar[:1],
                    target=image_edit_tar_concat,
                    reduction="none",
                ).mean()       
            else:
                log_prob_image_edit_tar_concat = F.log_softmax(image_edit_tar_concat_view, dim=-1)
                prob_video_edit_tar = F.softmax(video_edit_tar_view, dim=-1)
                mimic_latent_edit_kl_loss = F.kl_div(
                    input=log_prob_image_edit_tar_concat,
                    target=prob_video_edit_tar,
                    reduction="batchmean",
                )
        
            if self.config.training.use_latent_edit_jskl_loss:
                mimic_latent_edit_jskl_loss = self.jskl_loss(
                    image_edit_tar_concat_view,
                    video_edit_tar_view
                )

            if self.config.training.use_latent_edit_hellinger_loss:
                mimic_latent_edit_hellinger_loss = self.hellinger_loss(
                    image_edit_tar_concat_view,
                    video_edit_tar_view
                )


                
        loss_edit_contour = 0.0
        loss_edit_contour_weight = self.config.training.get("loss_edit_contour_weight", 1.0)

        loss_sense_contour = 0.0
        loss_sense_contour_weight = self.config.training.get("loss_sense_contour_weight", 0.5)
        if self.config.training.get("ref_timesteps", "none") == "none":
            # loss for target
            if 3 in sample_task_ids:
                target_latents_pred_unflatten = na.unflatten(target_latents_pred, target_latents_shape)
                noised_pred_unflatten = na.unflatten(noises_pred, target_latents_shape)
                target_latents_unflatten = na.unflatten(target_latents, target_latents_shape)
                target_noises_unflatten = na.unflatten(target_noises, target_latents_shape)

                target_latents_pred_unflatten_edit_contour = target_latents_pred_unflatten.copy()
                noised_pred_unflatten_edit_contour = noised_pred_unflatten.copy()
                target_latents_unflatten_edit_contour = target_latents_unflatten.copy()
                target_noises_unflatten_edit_contour = target_noises_unflatten.copy()

                for idx, (latents_pred, noised_pred, target_latent, target_noise, gt_edit_mask, task_id) in enumerate(zip(
                    target_latents_pred_unflatten,
                    noised_pred_unflatten,
                    target_latents_unflatten,
                    target_noises_unflatten,
                    gt_edit_mask_lst,
                    sample_task_ids,
                )):
                    if task_id == 3:
                        target_latents_pred_unflatten_edit_contour[idx] = latents_pred * gt_edit_mask
                        noised_pred_unflatten_edit_contour[idx] = noised_pred * gt_edit_mask
                        target_latents_unflatten_edit_contour[idx] = target_latent * gt_edit_mask
                        target_noises_unflatten_edit_contour[idx] = target_noise * gt_edit_mask
                    else:
                        target_latents_pred_unflatten_edit_contour[idx] = torch.zeros_like(latents_pred).to(latents_pred.device, latents_pred.dtype)
                        noised_pred_unflatten_edit_contour[idx] = torch.zeros_like(noised_pred).to(noised_pred.device, noised_pred.dtype)
                        target_latents_unflatten_edit_contour[idx] = torch.zeros_like(target_latent).to(target_latent.device, target_latent.dtype)
                        target_noises_unflatten_edit_contour[idx] = torch.zeros_like(target_noise).to(target_noise.device, target_noise.dtype)
                
                target_latents_pred_edit_contour, _ = na.flatten(target_latents_pred_unflatten_edit_contour)
                noised_pred_edit_contour, _ = na.flatten(noised_pred_unflatten_edit_contour)
                target_latents_edit_contour, _ = na.flatten(target_latents_unflatten_edit_contour)
                target_noises_edit_contour, _ = na.flatten(target_noises_unflatten_edit_contour)

                loss_edit_contour = F.mse_loss(
                    input=self.schedule.convert_to_pred(
                        x_0=target_latents_pred_edit_contour,
                        x_T=noised_pred_edit_contour,
                        t=timesteps_repeated,
                        pred_type=self.config.diffusion.loss.type,
                    ),
                    target=self.schedule.convert_to_pred(
                        x_0=target_latents_edit_contour,  # gt latent
                        x_T=target_noises_edit_contour,  # pure noise
                        t=timesteps_repeated,
                        pred_type=self.config.diffusion.loss.type,
                    ),
                    reduction="none",
                )  # 1d flatten
                loss_edit_contour = na.unflatten(loss_edit_contour, target_latents_shape)  # list with len=bs
                loss_edit_contour = torch.stack([x.mean() for x in loss_edit_contour])  # loss by sample
                loss_edit_contour = loss_edit_contour.mean()
            
            loss_sense_text_cross_attn_map = 0.0

            loss_sense_text_cross_attn_map_weight = self.config.training.get("loss_sense_text_cross_attn_map_weight", 1.0)
            loss_sense_text_cross_attn_map_lst = None
            if 9 in sample_task_ids or 19 in sample_task_ids:
                target_latents_pred_unflatten = na.unflatten(target_latents_pred, target_latents_shape)
                noised_pred_unflatten = na.unflatten(noises_pred, target_latents_shape)
                target_latents_unflatten = na.unflatten(target_latents, target_latents_shape)
                target_noises_unflatten = na.unflatten(target_noises, target_latents_shape)

                target_latents_pred_unflatten_sense_contour = target_latents_pred_unflatten.copy()
                noised_pred_unflatten_sense_contour = noised_pred_unflatten.copy()
                target_latents_unflatten_sense_contour = target_latents_unflatten.copy()
                target_noises_unflatten_sense_contour = target_noises_unflatten.copy()

                loss_sense_text_cross_attn_map_lst = [torch.tensor(0.0).to(target_latents_pred.device, target_latents_pred.dtype)] * len(sample_task_ids)

                for idx, (latents_pred, noised_pred, target_latent, target_noise, gt_sense_contour_mask, task_id) in enumerate(zip(
                    target_latents_pred_unflatten,
                    noised_pred_unflatten,
                    target_latents_unflatten,
                    target_noises_unflatten,
                    gt_sense_contour_mask_lst,
                    sample_task_ids,
                )):
                    if task_id == 9 or task_id == 19:
                        target_latents_pred_unflatten_sense_contour[idx] = latents_pred * gt_sense_contour_mask
                        noised_pred_unflatten_sense_contour[idx] = noised_pred * gt_sense_contour_mask
                        target_latents_unflatten_sense_contour[idx] = target_latent * gt_sense_contour_mask
                        target_noises_unflatten_sense_contour[idx] = target_noise * gt_sense_contour_mask

                        if task_id == 19 and len(sense_text_cross_attn_map_tar_lst) == len(sample_task_ids):
                            sense_text_cross_attn_map_tar = sense_text_cross_attn_map_tar_lst[idx].clone()
                            gt_sense_contour_mask_first_frame = gt_sense_contour_mask[:1, :, :, 0].squeeze(0).clone()
                            background_gt_sense_contour_mask_first_frame = 1 - gt_sense_contour_mask_first_frame.clone()
                            sense_text_cross_attn_map_tar_first_frame = sense_text_cross_attn_map_tar[:1, :, :, 0].squeeze(0).clone()
                            h, w = sense_text_cross_attn_map_tar_first_frame.shape
                            target_h, target_w = 2 * h, 2 * w
                            sense_text_cross_attn_map_tar_first_frame = F.interpolate(
                                sense_text_cross_attn_map_tar_first_frame.unsqueeze(0).unsqueeze(0),  # [1, 1, h, w]
                                size=(target_h, target_w),
                                mode='bilinear',
                                align_corners=False
                            ).squeeze(0).squeeze(0).clone()
                            loss_sense_text_cross_attn_map_lst[idx] = (sense_text_cross_attn_map_tar_first_frame * background_gt_sense_contour_mask_first_frame - sense_text_cross_attn_map_tar_first_frame * gt_sense_contour_mask_first_frame).mean()
                    else:
                        target_latents_pred_unflatten_sense_contour[idx] = torch.zeros_like(latents_pred).to(latents_pred.device, latents_pred.dtype)
                        noised_pred_unflatten_sense_contour[idx] = torch.zeros_like(noised_pred).to(noised_pred.device, noised_pred.dtype)
                        target_latents_unflatten_sense_contour[idx] = torch.zeros_like(target_latent).to(target_latent.device, target_latent.dtype)
                        target_noises_unflatten_sense_contour[idx] = torch.zeros_like(target_noise).to(target_noise.device, target_noise.dtype)
                
                target_latents_pred_sense_contour, _ = na.flatten(target_latents_pred_unflatten_sense_contour)
                noised_pred_sense_contour, _ = na.flatten(noised_pred_unflatten_sense_contour)
                target_latents_sense_contour, _ = na.flatten(target_latents_unflatten_sense_contour)
                target_noises_sense_contour, _ = na.flatten(target_noises_unflatten_sense_contour)

                loss_sense_contour = F.mse_loss(
                    input=self.schedule.convert_to_pred(
                        x_0=target_latents_pred_sense_contour,
                        x_T=noised_pred_sense_contour,
                        t=timesteps_repeated,
                        pred_type=self.config.diffusion.loss.type,
                    ),
                    target=self.schedule.convert_to_pred(
                        x_0=target_latents_sense_contour,  # gt latent
                        x_T=target_noises_sense_contour,  # pure noise
                        t=timesteps_repeated,
                        pred_type=self.config.diffusion.loss.type,
                    ),
                    reduction="none",
                )  # 1d flatten
                loss_sense_contour = na.unflatten(loss_sense_contour, target_latents_shape)  # list with len=bs
                # loss_sense_contour = torch.stack([x.mean() for x in loss_sense_contour])  # loss by sample
                # loss_sense_contour = loss_sense_contour.mean()
                loss_sense_contour_lst = []
                for idx, task_id in enumerate(sample_task_ids):
                    if task_id == 9 or task_id == 19:
                        loss_sense_contour_lst.append(loss_sense_contour[idx])
                if len(loss_sense_contour_lst) > 0:
                    loss_sense_contour = torch.stack([x.mean() for x in loss_sense_contour_lst])  # loss by sample
                    loss_sense_contour = loss_sense_contour.mean()                    
            if loss_sense_text_cross_attn_map_lst is not None:
                loss_sense_text_cross_attn_map_n_pos = sum([1 for t in loss_sense_text_cross_attn_map_lst if t != 0])
                if loss_sense_text_cross_attn_map_n_pos > 0:
                    loss_sense_text_cross_attn_map = sum(loss_sense_text_cross_attn_map_lst) / loss_sense_text_cross_attn_map_n_pos

            loss = F.mse_loss(
                input=self.schedule.convert_to_pred(
                    x_0=target_latents_pred,
                    x_T=noises_pred,
                    t=timesteps_repeated,
                    pred_type=self.config.diffusion.loss.type,
                ),
                target=self.schedule.convert_to_pred(
                    x_0=target_latents,  # gt latent
                    x_T=target_noises,  # pure noise
                    t=timesteps_repeated,
                    pred_type=self.config.diffusion.loss.type,
                ),
                reduction="none",
            )  # 1d flatten

            # loss by sample
            loss = na.unflatten(loss, target_latents_shape)  # list with len=bs
            loss = torch.stack([x.mean() for x in loss])  # loss by sample
            mimic_latent_edit_loss = mimic_latent_edit_kl_loss * mimic_latent_edit_kl_loss_weight + mimic_latent_edit_jskl_loss * mimic_latent_edit_jskl_loss_weight + mimic_latent_edit_hellinger_loss * mimic_latent_edit_hellinger_loss_weight
            total_loss = loss.mean() + mimic_latent_edit_loss + loss_edit_contour_weight * loss_edit_contour + loss_sense_contour_weight * loss_sense_contour + loss_sense_text_cross_attn_map_weight * loss_sense_text_cross_attn_map
            
            vis_timesteps = target_timesteps
        else:
            # loss for all item
            # compute the loss for both ref and target
            noises, _ = na.flatten(noises)
            timesteps_repeated = timesteps.repeat_interleave(item_seqlens)
            latents_pred, noises_pred = self.schedule.convert_from_pred(
                pred=pred,  # model output
                pred_type=self.sampler.prediction_type,
                x_t=latents_noised,  # noised latent
                t=timesteps_repeated,  # same shape as the flattened pred
            )

            loss = F.mse_loss(
                input=self.schedule.convert_to_pred(
                    x_0=latents_pred,
                    x_T=noises_pred,
                    t=timesteps_repeated,
                    pred_type=self.config.diffusion.loss.type,
                ),
                target=self.schedule.convert_to_pred(
                    x_0=latents,  # gt latent
                    x_T=noises,  # pure noise
                    t=timesteps_repeated,
                    pred_type=self.config.diffusion.loss.type,
                ),
                reduction="none",
            )  # 1d flatten
            loss = na.unflatten(loss, item_latents_shapes)

            # ref weight and target weight
            loss = torch.stack([x.mean() for x in loss])  # loss by item
            item_loss_weight = []
            for n_item in num_items.tolist():
                item_w = [0.2 for _ in range(n_item)]  
                item_w[-1] = 1.0
                item_loss_weight.extend(item_w)
            item_loss_weight = torch.tensor(item_loss_weight, device=get_device())
            total_loss = (loss * item_loss_weight).mean()

            vis_timesteps = timesteps

        return (
            {
                "loss/total": total_loss,
                "loss_edit/total": total_loss,
                **self.get_loss_by_buckets(vis_timesteps, loss),
                "edit/bs_local": num_items.size(0),
                "edit/attn_seqlen_local": seq_lens_patchify.sum().item(),
            },
            {
                "latents": latents,
                "latents_shapes": item_latents_shapes,
                "target_latents": target_latents,
                "target_latents_pred": target_latents_pred,
                "target_latents_shapes": target_latents_shape,
                "timesteps": target_timesteps,
            },
        )

    @log_on_entry
    @log_runtime
    def configure_vae_model(self, device=get_device()):
        self.vae_stride = self.config.vae.vae_stride
        self.vae = WanVAE(vae_pth=self.config.vae.checkpoint, device=device)
        if self.config.vae.compile:
            self.vae.encode = torch.compile(self.vae.encode, dynamic=True)

    @log_on_entry
    def configure_text_model(self, device=get_device()):
        self.text_encoder = T5EncoderModel(
            text_len=self.config.dit.model.text_len,
            dtype=torch.bfloat16,
            device=device,
            checkpoint_path=self.config.text.t5_checkpoint,
            tokenizer_path=self.config.text.t5_tokenizer,
        )

    @log_on_entry
    @log_runtime
    def configure_dit_fsdp_model(self):
        from utils.dependencies.Wan2_1.wan.modules.model import WanAttentionBlock
        from utils.dependencies.Wan2_1.wan.modules.na_model import NaWanAttentionBlock

        dit_blocks = (WanAttentionBlock, NaWanAttentionBlock)

        # init_model_shard_cpu_group(
        #     self.config.dit.fsdp.sharding_strategy,
        #     self.config.dit.fsdp.get("device_mesh", None),
        # )

        # Assert that dit has wrappable blocks.
        assert any(isinstance(m, dit_blocks) for m in self.dit.modules())

        # Define wrap policy on all dit blocks.
        def custom_auto_wrap_policy(module, recurse, *args, **kwargs):
            return recurse or isinstance(module, dit_blocks)

        # Configure FSDP settings.
        device_mesh, fsdp_strategy = self.get_fsdp_sharding_config(
            self.config.dit.fsdp.sharding_strategy,
            self.config.dit.fsdp.get("device_mesh", None),
        )
        settings = dict(
            auto_wrap_policy=custom_auto_wrap_policy,
            sharding_strategy=fsdp_strategy,
            backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
            device_id=get_local_rank(),
            use_orig_params=False,
            sync_module_states=True,
            forward_prefetch=True,
            limit_all_gathers=False,  # False for ZERO2.
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                buffer_dtype=torch.float32,
            ),
            device_mesh=device_mesh,
            param_init_fn=meta_param_init_fn,
        )

        # Apply FSDP.
        self.dit = FullyShardedDataParallel(self.dit, **settings)
        self.dit.to(get_device())

        if hasattr(self, "ema"):
            self.ema = FullyShardedDataParallel(self.ema, **settings)
            self.ema.to(get_device()).requires_grad_(False)


    @log_on_entry
    def configure_text_fsdp_model(self):
        # If FSDP is not enabled, put text_encoder to GPU and return.
        if not self.config.text.fsdp.enabled:
            self.text_encoder.to(get_device())
            return

        # from transformers.models.t5.modeling_t5 import T5Block
        from utils.dependencies.Wan2_1.wan.modules.t5 import T5SelfAttention

        text_blocks = (torch.nn.Embedding, T5SelfAttention)
        # text_blocks_names = ("QWenBlock", "QWenModel")  # QWen cannot be imported. Use str.

        def custom_auto_wrap_policy(module, recurse, *args, **kwargs):
            return recurse or isinstance(module, text_blocks)

        # Apply FSDP.
        text_encoder_dtype = getattr(torch, self.config.text.dtype)
        device_mesh, fsdp_strategy = self.get_fsdp_sharding_config(
            self.config.text.fsdp.sharding_strategy,
            self.config.text.fsdp.get("device_mesh", None),
        )
        self.text_encoder = FullyShardedDataParallel(
            module=self.text_encoder,
            auto_wrap_policy=custom_auto_wrap_policy,
            sharding_strategy=fsdp_strategy,
            backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
            device_id=get_local_rank(),
            use_orig_params=False,
            sync_module_states=False,
            forward_prefetch=True,
            limit_all_gathers=True,
            mixed_precision=MixedPrecision(
                param_dtype=text_encoder_dtype,
                reduce_dtype=text_encoder_dtype,
                buffer_dtype=text_encoder_dtype,
            ),
            device_mesh=device_mesh,
        )
        self.text_encoder.to(get_device()).requires_grad_(False)

    @torch.no_grad()
    @global_rank_zero_only
    @log_on_entry
    def write_visuals(
        self, step, is_edit_step, video_batch, image_batch, edit_batch, inputs, results
    ):
        MAX_VIS = 8

        # Split video and images.
        def split(samples):
            assert len(samples) == len(video_batch) + len(image_batch), (
                f"len(samples)={len(samples)}, len(video_batch)={len(video_batch)}, "
                f"len(image_batch)={len(image_batch)}"
            )
            return samples[: len(video_batch)], samples[len(video_batch) :]

        def concat_image_tensor(image_tensor_list):
            vis_img = torch.cat(image_tensor_list, dim=0)
            vis_img = rearrange(vis_img, "n h w c -> n c h w")
            return vis_img

        # Expand image as a single frame video for logging
        def img2vid(img):
            return rearrange(img, "c h w -> c 1 h w") if img.ndim == 3 else img

        # Convert latent channels to a grid for visualization.
        def latent_make_grid(latent):
            latent = rearrange(latent, "t h w c -> c t 1 h w")
            latent = [make_grid(x, nrow=4) for x in latent.unbind(dim=1)]
            latent = torch.stack(latent, dim=1)
            return latent

        if is_edit_step:
            seqlens = inputs["seq_lens"]
            latents_shapes = na.unflatten(
                inputs["item_latents_shapes"], inputs["num_items"].unsqueeze(-1)
            )
            edit_batchsize = len(edit_batch)

            latents = results["latents"]
            target_latents_pred = results["target_latents_pred"]
            taregt_latents_shapes = results["target_latents_shapes"]
            target_latents_pred = na.unflatten(target_latents_pred, taregt_latents_shapes)
            latents = latents.split(seqlens.tolist())

            vis_gt = []
            vis_pred = []
            vis_gt_caption = []
            vis_pred_caption = []
            for i in range(min(edit_batchsize, MAX_VIS)):
                one_sample_latents = latents[i]  # flatten
                one_sample_shot_shapes = latents_shapes[i]

                one_sample_latents_byshots = na.unflatten(
                    one_sample_latents, one_sample_shot_shapes
                )  # list of t,h,w,c
                one_sample_latents_byshots = [
                    t[:1] for t in one_sample_latents_byshots
                ]  # visualize the first frame only, compatible with video refs
                one_sample_target_pred = target_latents_pred[i][0:1]

                vis_gt.extend(self.vae_decode(one_sample_latents_byshots))
                vis_pred.extend(self.vae_decode([one_sample_target_pred]))
                vis_gt_caption.extend(edit_batch[i]["online_caption"])
                vis_pred_caption.append(f"timesteps: {results['timesteps'][i].item()}") 

            self.writer.log_images(
                step=step,
                images={
                    "edit/ref_target": [i.squeeze() for i in vis_gt],
                    "edit/pred": [i.squeeze() for i in vis_pred],
                },
                value_range=(-1, 1),
                captions={
                    "edit/ref_target": vis_gt_caption,
                    "edit/pred": vis_pred_caption,
                },
            )

        else:
            latents = na.unflatten(results["latents"], results["latents_shapes"])
            latents_pred = na.unflatten(results["latents_pred"], results["latents_shapes"])
            latents_noised = na.unflatten(results["latents_noised"], results["latents_shapes"])

            video_latents, image_latents = split(latents)  # image_latents is a list of [t,h,w,c]
            video_latents_pred, image_latents_pred = split(latents_pred)
            video_latents_noised, image_latents_noised = split(latents_noised)
            video_timesteps, image_timesteps = split(results["timesteps"].tolist())

            # vae decode image
            image_vae = self.vae_decode(
                image_latents
            )  # gt encode decode, is a list of [3, t=1, h, w]
            image_pred = self.vae_decode(image_latents_pred)  # pred

            self.writer.log_images(
                step=step,
                images={
                    "image/latents": [i.squeeze() for i in image_vae],  # list
                    "image/pred": [i.squeeze() for i in image_pred],
                },
                value_range=(-1, 1),
                captions={
                    "image/latents": [sample["text"] for sample in image_batch],
                    "image/pred": [f"timesteps: {round(t, 2)}" for t in image_timesteps],
                },
            )

            self.writer.log_videos(
                step=step,
                videos={
                    "video/latents": list(map(latent_make_grid, video_latents)),
                    "video/latents_pred": list(map(latent_make_grid, video_latents_pred)),
                    "video/latents_noised": list(map(latent_make_grid, video_latents_noised)),
                },
                captions={
                    "video/latents": [sample["text"] for sample in video_batch],
                    "video/latents_pred": [f"timesteps: {round(t, 2)}" for t in video_timesteps],
                },
                value_range=(-1, 1),
                value_format="NCTHW",
                fps=self.config.writer.settings.fps,
            )

    def timestep_transform(self, timesteps: Tensor, latents_shapes: Tensor):
        # Skip if not needed.
        if not self.config.diffusion.timesteps.get("transform", False):
            return timesteps

        shift_scale = self.config.diffusion.timesteps.get("shift_scale", 5.0)

        # Compute resolution.
        vt = self.config.vae.model.get("temporal_downsample_factor", 4)
        vs = self.config.vae.model.get("spatial_downsample_factor", 8)
        frames = (latents_shapes[:, 0] - 1) * vt + 1
        heights = latents_shapes[:, 1] * vs
        widths = latents_shapes[:, 2] * vs

        # Compute shift factor.
        def get_lin_function(x1, y1, x2, y2):
            m = (y2 - y1) / (x2 - x1)
            b = y1 - m * x1
            return lambda x: m * x + b

        # noise scheduler from matianxiang
        space_shift_fn = get_lin_function(x1=256 * 256, y1=0.5, x2=1024 * 1024, y2=1.15)
        temp_shift_fn = get_lin_function(x1=1, y1=0, x2=121, y2=1.64)
        shift = torch.exp(space_shift_fn(heights * widths) + temp_shift_fn(frames))

        # Shift timesteps.
        # math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)
        # shift / (shift + 1 / t - 1) = shift * t / (1 + (shift - 1) * t)
        timesteps = timesteps / self.schedule.T
        timesteps = shift * timesteps / (1 + (shift - 1) * timesteps)
        timesteps = timesteps * self.schedule.T
        return timesteps

    def vae_sample(self, batch):
        device = get_device()
        dtype = getattr(torch, self.config.vae.dtype)
        device_kwargs = {"device": device, "non_blocking": True}

        scale = self.config.vae.scaling_factor
        shift = self.config.vae.get("shifting_factor", 0.0)
        if isinstance(scale, ListConfig):
            scale = torch.tensor(scale, device=device, dtype=dtype)
            scale = scale.view(1, 1, 1, self.config.vae.model.latent_channels)
        if isinstance(shift, ListConfig):
            shift = torch.tensor(shift, device=device, dtype=dtype)
            shift = shift.view(1, 1, 1, self.config.vae.model.latent_channels)

        def _sample(x):
            x = rearrange(x, "f h w c -> f c h w")
            dist = DiagonalGaussianDistribution(x.to(**device_kwargs))
            x = dist.sample()
            x = rearrange(x, "f c h w -> f h w c")
            x = (x - shift) * scale
            return x

        for i, sample in enumerate(batch):
            sample["latent"] = _sample(sample["latent"])

            if "latent_last" in sample:
                sample["latent_last"] = _sample(sample["latent_last"])
        return batch

    def vae_sample_single(self, single_sample):
        device = get_device()
        dtype = getattr(torch, self.config.vae.dtype)
        device_kwargs = {"device": device, "non_blocking": True}

        scale = self.config.vae.scaling_factor
        shift = self.config.vae.get("shifting_factor", 0.0)
        if isinstance(scale, ListConfig):
            scale = torch.tensor(scale, device=device, dtype=dtype)
            scale = scale.view(1, 1, 1, self.config.vae.model.latent_channels)
        if isinstance(shift, ListConfig):
            shift = torch.tensor(shift, device=device, dtype=dtype)
            shift = shift.view(1, 1, 1, self.config.vae.model.latent_channels)

        def _sample(x):
            x = rearrange(x, "f h w c -> f c h w")
            dist = DiagonalGaussianDistribution(x.to(**device_kwargs))
            x = dist.sample()
            x = rearrange(x, "f c h w -> f h w c")
            x = (x - shift) * scale
            return x

        single_sample = _sample(single_sample)
        return single_sample

    @torch.no_grad()
    def vae_encode(self, samples: List[Tensor]) -> List[Tensor]:
        # samples: each with [C, T, H, W]
        use_sample = self.config.vae.get("use_sample", False)
        latents = []
        assert not use_sample, "wan vae interface return latent directly"
        if len(samples) > 0:
            device = get_device()

            latents = self.vae.encode(samples, device)  # already scale
            latents = [rearrange(latent, "c f h w -> f h w c") for latent in latents]

        return latents

    def prepare_input(
        self, video_batch: List[Dict[str, Any]], image_batch: List[Dict[str, Any]], step: int, t2v_step_num: int
    ) -> Dict[str, Tensor]:
        total_batch = [*video_batch, *image_batch]
        batch_size = len(total_batch)
        video_batch_size = torch.tensor(len(video_batch), device=get_device())
        image_batch_size = torch.tensor(len(image_batch), device=get_device())

        if not self.use_offline_emb:
            assert False

            # Text embedding.
            text = [sample["text"] for sample in total_batch]
            text = [t if random.random() >= self.config.text.dropout else "" for t in text]
            text_embeds, text_shapes = self.text_encode(text)

            # VAE embedding.
            videos = [sample["video"] for sample in video_batch]
            images = [sample["image"] for sample in image_batch]
            latents = self.vae_encode([*videos, *images])

        else:
            # Newly added code: multi-shot inputs preprocessing
            device_kwargs = {"device": get_device(), "non_blocking": True}

            # Vae embedding slicing
            latents = []
            f_num = []
            use_mimic_latent_loss = 0
            for i, sample in enumerate(total_batch):
                if i >= video_batch_size and i < video_batch_size + self.config.training.mimic_latent_kl_num and t2v_step_num % self.config.training.mimic_latent_loss_interval == 0 and self.config.training.use_latent_kl_loss == True: # mimic_latent_kl_num: 1
                    use_mimic_latent_loss = 1
                    video_batch[0]["latent"] = video_batch[0]["latent"][:random.choice([9, 12, 15])].clone()
                    if len(video_batch) > 1:
                        image_latent = sample["latent"].clone()
                        text_emb_still = sample["text_emb_still"]
                        image_latent = rearrange(image_latent, "t h w c -> c t h w").to(get_device())
                        image = self.vae.decode([image_latent])[0].float().cpu()
                        image = image.clip(-1, 1)
                        motion_video, _ = self.lim.generate_motion_videos([image], num_frames_lst=[random.choice([13, 25, 37, 49, 61])])
                        latent = self.vae_encode([motion_video[0].to(get_device())])[0]
                        video_batch[1]["latent"] = latent.clone()
                        video_batch[1]["text_emb"] = text_emb_still.clone()
                    sample["latent"] = video_batch[0]["latent"][:1].clone()
                    sample["text_emb"] = video_batch[0]["text_emb_first_frame"].clone()
                    video_batch[0]["text_emb"] = video_batch[0]["text_emb_first_frame"].clone()
                    break
            for i, sample in enumerate(total_batch):
                f, h, w, _ = sample["latent"].shape
                f_num.append(f)
                latents.append(sample["latent"].to(**device_kwargs))
            f = max(f_num)

            pt, ph, pw = self.config.dit.model.patch_size
            seq_lens = [torch.tensor(latent.shape[0:-1]).prod().item() for latent in latents]
            seq_lens_patchify = torch.tensor(
                [l / (ph * pw) for l in seq_lens], device=get_device(), dtype=torch.long
            )

            latents_last = [sample.get("latent_last") for sample in total_batch]
            latents_last = [
                latent.to(**device_kwargs) if latent is not None else None
                for latent in latents_last
            ]

            # Text embedding.
            def _dropout_or_not(emb):
                return (
                    emb.to(**device_kwargs)
                    if random.random() >= self.config.text.dropout
                    else self.text_null_embedding + emb.to(**device_kwargs) * 0.0
                )

            text_embeds = []
            for sample in total_batch:
                # text_embeds.append(_dropout_or_not(sample["text_emb"]))
                text_embeds.append(sample["text_emb"])
            text_embeds, text_shapes = na.flatten(text_embeds)

        # Sample conditions.
        latents_cond, task_ids = self.sample_conditions(latents, latents_last)

        # Convert variable size tensor list to a single flattened tensor for nadit input.
        latents, latents_shapes = na.flatten(latents)
        latents_cond, _ = na.flatten(latents_cond)

        # Cast latents to fp32 to avoid error.
        latents = latents.float()
        latents_cond = latents_cond.float()

        # Diffusion process.
        noises = torch.randn_like(latents)
        timesteps = self.training_timesteps.sample([batch_size], device=get_device())
        timesteps = self.timestep_transform(timesteps, latents_shapes)
        if use_mimic_latent_loss:
            for num in range(video_batch_size, video_batch_size + self.config.training.mimic_latent_kl_num):
                timesteps[num] = timesteps[0].clone()
        timesteps_repeated = timesteps.repeat_interleave(latents_shapes.prod(-1))
        latents_noised = self.schedule.forward(latents, noises, timesteps_repeated)
        if use_mimic_latent_loss:
            latents_noised_unflatten_lst = na.unflatten(latents_noised, latents_shapes)
            noises_unflatten_lst = na.unflatten(noises, latents_shapes)
            for num in range(video_batch_size, video_batch_size + self.config.training.mimic_latent_kl_num):
                latents_noised_unflatten_lst[num] = latents_noised_unflatten_lst[0][:1].clone()
                noises_unflatten_lst[num] = noises_unflatten_lst[0][:1].clone()
            latents_noised, _ = na.flatten(latents_noised_unflatten_lst)
            noises, _ = na.flatten(noises_unflatten_lst)

        return {
            "latents": latents,
            "latents_shapes": latents_shapes,
            "latents_cond": latents_cond,
            "latents_noised": latents_noised,
            "noises": noises,
            "timesteps": timesteps,
            "timesteps_repeated": timesteps_repeated,
            "text_embeds": text_embeds,
            "text_shapes": text_shapes,
            "video_batch_size": video_batch_size,
            "image_batch_size": image_batch_size,
            "video_task_ids": task_ids[:video_batch_size],
            "seq_lens_patchify": seq_lens_patchify,
            "image_weight_map": None,
            "uttid": torch.ByteTensor(
                bytearray(",".join([sample.get("uttid", "") for sample in total_batch]), "utf-8")
            ).to(device=get_device(), non_blocking=True),
            "shard": torch.ByteTensor(
                bytearray(
                    ",".join(
                        [
                            sample["dataset_state"].shard
                            for sample in total_batch
                            if "dataset_state" in sample
                        ]
                    ),
                    "utf-8",
                )
            ).to(device=get_device(), non_blocking=True),
            "use_mimic_latent_loss": use_mimic_latent_loss,
        }

    @barrier_on_entry
    @log_on_entry
    def training_loop(self):
        assert self.use_offline_emb

        # Set steps.
        init_step = self.resume.step + 1 if self.resume else 0
        last_step = self.config.training.steps
        step = init_step

        # Set up progress bar.
        pbar = tqdm(
            initial=init_step - 1,
            total=last_step - 1,
            dynamic_ncols=True,
            disable=get_local_rank() != 0,
        )

        # Set up manual garbage collection.
        # Manual gc prevents performance slowdown over time.
        gc.disable()
        gc.collect()

        # Set up data iterator.
        t2i_t2v_data_iter = iter(self.databalancer)
        edit_data_iter = iter(self.edit_data_iter)

        # Start the profiler.
        if self.profiler:
            self.profiler.start()

        # Loop over the dataloader.
        while step < last_step:
            # Start iter timing.
            if self.log_mfu:
                self.mfu_start.record()
            if step == init_step + 10:
                set_pg_timeouts(self.dit, self.logger)

            # Get batch.
            rng = np.random.default_rng(step)  # ensure all ranks share the same tasks
            is_edit_step = rng.random() < self.config.data.get("edit_prob", 0.2)

            if is_edit_step:
                # edit step
                dataloading_start_time = time.perf_counter()
                edit_batch = next(edit_data_iter)
                dataloading_time = time.perf_counter() - dataloading_start_time

                # set seed for prepare inputs
                data_iterationse = self.edit_data_iter.iteration
                set_seed(
                    self.seed + self.dp_group_size * data_iterationse + self.dp_rank,
                    same_across_ranks=True,
                )

                with enable_flops_accumulate():
                    inputs = self.prepare_edit_shots_input(edit_batch)

            else:
                # t2v step
                # Get batch
                dataloading_start_time = time.perf_counter()
                video_ratio = self.datamixer_schedule[step]
                self.datamixer.set_video_ratio(video_ratio)
                video_batch, image_batch = next(t2i_t2v_data_iter)
                dataloading_time = time.perf_counter() - dataloading_start_time

                inputs = self.prepare_t2x_input_warp(step, video_batch, image_batch)

            # Train body
            for sp_idx, inputs in enumerate(sync_inputs(inputs, self.sp_data_rank_order)):
                # Set seed for training_step
                set_seed(
                    self.seed + self.dp_group_size * step + self.dp_rank,
                    same_across_ranks=True,
                )

                if self.sp_rank == self.sp_data_rank_order[sp_idx]:
                    if is_edit_step:
                        self.edit_dataloader.update_state_dict(edit_batch)
                    else:
                        if self.config.data.get("video"):
                            self.video_dataloader.update_state_dict(video_batch)

                        if self.config.data.get("image"):
                            self.image_dataloader.update_state_dict(image_batch)

                # Train step
                uttid = inputs.pop("uttid")
                shard = inputs.pop("shard")
                with enable_flops_accumulate():
                    if is_edit_step:
                        losses, results = self.edit_training_step(step, **inputs)
                    else:
                        losses, results = self.training_step(step, **inputs)

                # For detecting faulty machines that cause unexpected NAN.
                if self.config.training.get("nan_detection", False):
                    has_nan = losses["loss/origin"].isnan().any()
                    result = has_nan.new_empty(get_world_size())
                    torch.distributed.all_gather_into_tensor(result, has_nan)
                    nan_ranks = result.nonzero(as_tuple=True)[0]
                    execs = (nan_ranks // torch.cuda.device_count()).unique()
                    nan_ranks = nan_ranks.tolist()
                    if get_local_rank() == 0 and len(nan_ranks) > 0:
                        self.logger.info(
                            f"[NAN detection] "
                            f"nan_ranks={nan_ranks} "
                            f"exec_ids={execs.tolist()}"
                        )
                    if has_nan:
                        uttid = uttid.cpu().numpy().tobytes().decode("utf-8")
                        shard = shard.cpu().numpy().tobytes().decode("utf-8")
                        self.logger.warning(
                            f"step={step} DETECT NAN!! uttid={uttid} shard={shard} "
                            f"latent {inputs['latents'].isnan().any()} losses={losses}"
                        )
                        exit(1)

                # Loss backward.
                losses.pop("loss/origin", None)
                accumulation = self.config.training.get("gradient_accumulation", 1)
                losses["loss/total"].div(accumulation).backward()

                stats_optimizer = self.optimizer_step(step)

                # Update ema.
                if hasattr(self, "ema"):
                    for tgt, src in zip(self.ema.parameters(), self.dit.parameters(), strict=True):
                        tgt.data.lerp_(src.data.to(tgt), 1 - self.config.ema.decay)

                # Record gpu mem
                stats_gpu = self.get_gpu_memory_statistics()
                self.metrics_max_accumulator.add(**stats_gpu)
                if (step + 1) % 50 == 0:
                    self.clean_gpu_memory_statistics()

                # End iter timing, get training mfu.
                if self.log_mfu:
                    self.mfu_end.record()
                    torch.cuda.synchronize()

                # Save checkpoints.
                if (step + 1) % self.config.persistence.interval == 0:
                    is_last_save = step + self.config.persistence.interval >= last_step
                    async_save = self.config.persistence.get("async_save", True)
                    self.save_checkpoint(step, blocking=is_last_save or (not async_save))

                # Get timesteps statistics.
                if self.config.writer.interval.get("timesteps", -1) > 0:
                    self.timesteps_accumulator.update_timesteps(inputs)
                    if (step + 1) % self.config.writer.interval.timesteps == 0:
                        self.timesteps_accumulator.reduce_hist(step)

                if is_edit_step:
                    stats_latents = self.get_edit_latents_statistics(results, inputs)
                else:
                    stats_latents = self.get_latents_statistics(results)
                stats_mfu, stats_compute, iter_time = self.get_mfu_statistics(step)
                if self.log_mfu and self.config.writer.get("log_mfu_compute_itertime", False):
                    self.logger.info(f"{step=} {stats_mfu}, {stats_compute}, {iter_time}")
                stats_mlao = self.get_mlao_statistics()
                self.metrics_avg_accumulator.add(
                    **losses,
                    **stats_latents,
                    **stats_mfu,
                    **stats_mlao,
                    **stats_optimizer,
                )
                self.compute_accumulator.add(**stats_compute)

                # Write metrics.
                if (step + 1) % self.config.writer.interval.metrics == 0:
                    self.write_metrics(step)

                # Write timesteps.
                if (
                    self.config.writer.interval.get("timesteps", -1) > 0
                    and (step + 1) % self.config.writer.interval.timesteps == 0
                ):
                    self.timesteps_accumulator.write_hist(step)

                # Write visuals and Validation.
                if (
                    self.config.writer.interval.visuals > 0
                    and (step + 1) % self.config.writer.interval.visuals == 0
                ):
                    # write_visual only needs the text field of video_batch; filter to avoid broadcast VRAM usage
                    def _filter_video_batch_fields(
                        data_batch, keep_fields=["text", "online_caption"]
                    ):
                        return [
                            {key: item[key] for key in keep_fields if key in item}
                            for item in data_batch
                        ]

                    if not is_edit_step:
                        video_batch_sp_data_rank, image_batch_sp_data_rank = sync_data(
                            (
                                _filter_video_batch_fields(video_batch),
                                _filter_video_batch_fields(image_batch),
                            ),
                            self.sp_data_rank_order[sp_idx],
                            name="batch_data",
                        )
                    else:
                        edit_batch_sp_data_rank = sync_data(
                            _filter_video_batch_fields(edit_batch),
                            self.sp_data_rank_order[sp_idx],
                            name="edit_batch",
                        )
                    self.write_visuals(
                        step,
                        is_edit_step,
                        video_batch_sp_data_rank if not is_edit_step else None,
                        image_batch_sp_data_rank if not is_edit_step else None,
                        edit_batch_sp_data_rank if is_edit_step else None,
                        inputs,
                        results,
                    )

                # Update progress bar.
                pbar.set_postfix(
                    {
                        "loss": losses["loss/total"].item(),
                        "lr": self.optimizer.param_groups[0]["lr"],
                        "is_edit": is_edit_step,
                        "seq": stats_latents["latents/seq_len"],
                        "seq_attn": stats_latents["latents/seq_len_attn"],
                        "img": len(image_batch) if not is_edit_step else 0,
                        "vid": len(video_batch) if not is_edit_step else 0,
                        # "ratio": video_ratio,
                        "t_data": dataloading_time,
                        # **stats_mfu,
                    },
                    refresh=False,
                )
                pbar.update()

                # Do garbage collection.
                if (step + 1) % 10 == 0:
                    gc.collect()

                # Profiler step
                if self.profiler:
                    self.profiler.step()

                # Start next iter timing.
                if self.log_mfu:
                    self.mfu_start.record()

                step += 1

        # End the profiler.
        if self.profiler:
            self.profiler.stop()

    def t2v_training_step(self, step, data_iter):
        # Get batch
        dataloading_start_time = time.perf_counter()
        video_ratio = self.datamixer_schedule[step]
        self.datamixer.set_video_ratio(video_ratio)
        video_batch, image_batch = next(data_iter)
        dataloading_time = time.perf_counter() - dataloading_start_time

        if self.use_offline_emb:
            for sample in video_batch:
                sample["text_emb"] = list(sample["text_emb"].split(sample["text_emb_len"]))
            for sample in image_batch:
                sample["text_emb"] = [sample["text_emb"]]

            if len(image_batch) > 0:
                if "latent" not in image_batch[0] or "fake_latent" in image_batch[0]:
                    self.logger.debug(
                        f"Start image vae online compute for step {step},"
                        f"n_img={len(image_batch)}, n_video={len(video_batch)}"
                    )

                    images = [sample["image"].unsqueeze(1) for sample in image_batch]
                    latents = self.vae_encode(images)

                    for sample, latent in zip(image_batch, latents, strict=True):
                        sample["latent"] = latent
                    self.logger.debug(
                        f"Finish image vae online compute for step {step},"
                        f"n_img={len(image_batch)}, n_video={len(video_batch)}"
                    )
                else:
                    image_batch = self.vae_sample(image_batch)
            if len(video_batch) > 0:
                if all([not sample.get("fake_latent", False) for sample in video_batch]):
                    # all samples have offline-latent
                    video_batch = self.vae_sample(video_batch)
                else:
                    # online vae
                    # frames: shape=[C,T,H,W]
                    online_samples = [sample["frames"] for sample in video_batch]

                    online_latents = self.vae_encode(online_samples)
                    for video_sample, latent in zip(video_batch, online_latents, strict=True):
                        video_sample["latent"] = latent

        if self.force_compute_text_emb:
            self.logger.debug(
                f"Start text_encoder online compute for step {step},"
                f"n_img={len(image_batch)}, n_video={len(video_batch)}"
            )
            for batch, caption_func in [
                (image_batch, lambda s: s["online_caption"]),
                (video_batch, lambda s: s["online_caption"][0] + s["online_caption"][1]),
            ]:
                if batch:
                    texts = [
                        (
                            caption_func(sample)
                            if random.random() >= self.config.text.dropout
                            else ""
                        )
                        for sample in batch
                    ]
                    context = self.text_encoder(texts, get_device())
                    for sample, text_emb in zip(batch, context):
                        sample["text_emb"] = text_emb

        # Get t2v data statistics.
        stats_data = self.get_data_statistics(video_batch, image_batch)
        self.metrics_avg_accumulator.add(**stats_data["avg"])
        self.metrics_min_accumulator.add(**stats_data["min"])
        self.metrics_max_accumulator.add(**stats_data["max"])

        # Set seed for prepare_input
        if self.config.data.get("use_m_dataloader", False):
            if self.config.data.get("prefetch_batches", 1) > 1:
                data_iterationse = self.databalancer.iteration
            else:
                if self.config.data.get("video"):
                    data_iterationse = self.datamixer.video_dataset.iteration

                elif self.config.data.get("image"):
                    data_iterationse = self.datamixer.image_dataset.iteration
                else:
                    assert False
            set_seed(
                self.seed + self.dp_group_size * data_iterationse + self.dp_rank,
                same_across_ranks=True,
            )

        # Prepare inputs.
        with enable_flops_accumulate():
            inputs = self.prepare_input(video_batch, image_batch)

        # Get Input token statistics.
        token_stats = self.get_token_statistics(inputs)
        self.metrics_avg_accumulator.add(**token_stats["avg"])
        self.metrics_min_accumulator.add(**token_stats["min"])
        self.metrics_max_accumulator.add(**token_stats["max"])

        # Train body
        # broadcast data within a sequence parallel group
        for sp_idx, inputs in enumerate(sync_inputs(inputs, self.sp_data_rank_order)):

            if self.config.data.get("use_m_dataloader", False):
                set_seed(
                    self.seed + self.dp_group_size * step + self.dp_rank,
                    same_across_ranks=True,
                )

            if self.sp_rank == self.sp_data_rank_order[sp_idx]:
                if self.config.data.get("video"):
                    self.video_dataloader.update_state_dict(video_batch)

                if self.config.data.get("image"):
                    self.image_dataloader.update_state_dict(image_batch)

            # Train step.
            uttid = inputs.pop("uttid")
            shard = inputs.pop("shard")
            with enable_flops_accumulate():
                losses, results = self.training_step(step, **inputs)

            # For detecting faulty machines that cause unexpected NAN.
            if self.config.training.get("nan_detection", False):
                has_nan = losses["loss/origin"].isnan().any()
                result = has_nan.new_empty(get_world_size())
                torch.distributed.all_gather_into_tensor(result, has_nan)
                nan_ranks = result.nonzero(as_tuple=True)[0]
                execs = (nan_ranks // torch.cuda.device_count()).unique()
                nan_ranks = nan_ranks.tolist()
                if get_local_rank() == 0 and len(nan_ranks) > 0:
                    self.logger.info(
                        f"[NAN detection] " f"nan_ranks={nan_ranks} " f"exec_ids={execs.tolist()}"
                    )
                if has_nan:
                    uttid = uttid.cpu().numpy().tobytes().decode("utf-8")
                    shard = shard.cpu().numpy().tobytes().decode("utf-8")
                    self.logger.warning(
                        f"step={step} DETECT NAN!! uttid={uttid} shard={shard} "
                        f"latent {inputs['latents'].isnan().any()} losses={losses}"
                    )
                    exit(1)

        results["t_data"] = dataloading_time
        return inputs, losses, results, image_batch, video_batch

    def training_step(
        self,
        step: int,
        *,
        latents: Tensor,
        latents_shapes: Tensor,
        latents_cond: Tensor,
        latents_noised: Tensor,
        noises: Tensor,
        timesteps: Tensor,
        timesteps_repeated: Tensor,
        text_embeds: Tensor,
        text_shapes: Tensor,
        video_batch_size: Tensor,
        image_batch_size: Tensor,
        video_task_ids: Tensor,
        seq_lens_patchify: Tensor,
        image_weight_map: Tensor | None,
        use_mimic_latent_loss: int, 
    ):
        # Gather world batch size.
        world_total_batch_size = torch.stack([video_batch_size, image_batch_size])
        world_task_batch_size = torch.stack([(video_task_ids == i).sum() for i in range(4)])

        handler_list = [
            all_reduce(world_total_batch_size, op=ReduceOp.SUM, async_op=True),
            all_reduce(world_task_batch_size, op=ReduceOp.SUM, async_op=True),
        ]

        latents_noised_wan_dit_input_origin = na.unflatten(latents_noised, latents_shapes)
        latents_noised_wan_dit_input_reshape = [
            tensor.permute(3, 0, 1, 2) for tensor in latents_noised_wan_dit_input_origin
        ]
        text_embeds_wan_dit_input = na.unflatten(text_embeds, text_shapes)

        # DiT model forward
        with amp.autocast(dtype=torch.bfloat16):
            pred, _ = self.dit(
                x=latents_noised_wan_dit_input_reshape,
                t=timesteps,
                sample_seqlens=seq_lens_patchify,
                num_items=torch.tensor(
                    [1] * len(latents_noised_wan_dit_input_reshape),
                    dtype=torch.long,
                    device=get_device(),
                ),
                sample_task_ids=None,
                context=text_embeds_wan_dit_input,
            )
        pred = [rearrange(pred_, "c f h w -> f h w c") for pred_ in pred]
        pred, _ = na.flatten(pred)

        latents_pred, noises_pred = self.schedule.convert_from_pred(
            pred=pred,
            pred_type=self.sampler.prediction_type,
            x_t=latents_noised,
            t=timesteps_repeated,
        )

        mimic_latent_kl_loss = 0.0
        mimic_latent_jskl_loss = 0.0
        mimic_latent_hellinger_loss = 0.0
        mimic_latent_loss = 0.0

        if use_mimic_latent_loss and (self.config.training.use_latent_kl_loss or self.config.training.use_latent_jskl_loss or self.config.training.use_latent_hellinger_loss):
            total_latents_pred = na.unflatten(latents_pred, latents_shapes)
            video_latents = total_latents_pred[:video_batch_size]
            image_latents = total_latents_pred[video_batch_size:]

            if self.config.training.use_latent_kl_loss or self.config.training.use_latent_jskl_loss or self.config.training.use_latent_hellinger_loss:
                image_latents_concatenate = torch.cat(image_latents[:self.config.training.mimic_latent_kl_num], dim=0)
                first_video_random_indices = torch.linspace(0, video_latents[0].size(0)-1, self.config.training.mimic_latent_kl_num).long()
                if self.config.training.mimic_latent_kl_num == 1:
                    first_video_random_frame_latents = video_latents[0][:self.config.training.mimic_latent_kl_num]
                else:
                    first_video_random_frame_latents = video_latents[0][first_video_random_indices]
            
            if self.config.training.use_latent_kl_loss:
                image_latents_concatenate_view = image_latents_concatenate.view(
                    image_latents_concatenate.size(0), -1
                )
                first_video_random_frame_latents_view = first_video_random_frame_latents.view(
                    first_video_random_frame_latents.size(0), -1
                )
                    
                log_prob_image_latents_concatenate = F.log_softmax(image_latents_concatenate_view, dim=-1)
                prob_first_video_random_frame_latents = F.softmax(first_video_random_frame_latents_view, dim=-1)
                mimic_latent_kl_loss = F.kl_div(
                    input=log_prob_image_latents_concatenate,
                    target=prob_first_video_random_frame_latents,
                    reduction="batchmean",
                )

            if self.config.training.use_latent_jskl_loss:
                mimic_latent_jskl_loss = self.jskl_loss(
                    image_latents_concatenate,
                    first_video_random_frame_latents
                )

            if self.config.training.use_latent_hellinger_loss:
                mimic_latent_hellinger_loss = self.hellinger_loss(
                    image_latents_concatenate,
                    first_video_random_frame_latents
                )

        # Compute mse per sample loss
        loss = F.mse_loss(
            input=self.schedule.convert_to_pred(
                x_0=latents_pred,
                x_T=noises_pred,
                t=timesteps_repeated,
                pred_type=self.config.diffusion.loss.type,
            ),
            target=self.schedule.convert_to_pred(
                x_0=latents,
                x_T=noises,
                t=timesteps_repeated,
                pred_type=self.config.diffusion.loss.type,
            ),
            reduction="none",
        )
        loss = na.unflatten(loss, latents_shapes)
        loss = torch.stack([x.mean() for x in loss])

        # Compute loss weighting based on predefined weight or data ratio
        video_weight = self.config.training.get("video_loss_weight", self.datamixer_schedule[step]) # 0.8
        image_weight = 1 - video_weight
        mimic_latent_kl_weight = self.config.training.get("mimic_latent_kl_loss_weight", 0.1)
        mimic_latent_jskl_weight = self.config.training.get("mimic_latent_jskl_loss_weight", 0.1)
        mimic_latent_hellinger_weight = self.config.training.get("mimic_latent_hellinger_loss_weight", 0.01)

        for handler in handler_list:
            handler.wait()
        world_size = get_world_size() // get_sequence_parallel_world_size()
        world_total_batch_size //= get_sequence_parallel_world_size()
        world_video_batch_size, world_image_batch_size = world_total_batch_size

        # Compute video and image loss separately and sum them by ratio.
        video_batch_loss, image_batch_loss = loss.split([video_batch_size, image_batch_size])
        video_loss = (
            video_batch_loss.sum()
            .div(world_video_batch_size / world_size)
            .nan_to_num()
            .clamp(0.0, 5.0)  # clamp 5.0 for bad data hacking
        )
        image_loss = (
            image_batch_loss.sum()
            .div(world_image_batch_size / world_size)
            .nan_to_num()
            .clamp(0.0, 100.0)
        )
        mimic_latent_loss = mimic_latent_kl_weight * mimic_latent_kl_loss + \
                            mimic_latent_jskl_weight * mimic_latent_jskl_loss + \
                            mimic_latent_hellinger_weight * mimic_latent_hellinger_loss
        total_loss_ori = video_weight * video_loss + image_weight * image_loss + mimic_latent_loss
        total_loss = loss.mean() + mimic_latent_loss

        # Compute video t2v/i2v/v2v task loss separately and sum them by ratio.
        world_task_batch_size //= get_sequence_parallel_world_size()
        task_batch_losses = [video_batch_loss[video_task_ids == i] for i in range(4)]
        task_batch_timesteps = [
            timesteps[:video_batch_size][video_task_ids == i] for i in range(4)
        ]
        task_batch_loss = torch.stack([i.sum() for i in task_batch_losses])

        t2v_loss, i2v_loss, v2v_loss, i2v_last_loss = (
            task_batch_loss.div(world_task_batch_size / world_size).nan_to_num().clamp(0.0, 100.0)
        )
        t2v_ratio, i2v_ratio, v2v_ratio, i2v_last_ratio = (
            world_task_batch_size / world_task_batch_size.sum()
        )
        return (
            {
                "loss/total_ori": total_loss_ori,
                "loss/total": total_loss_ori, #total_loss,
                "loss/video": video_loss,
                "loss/image": image_loss,
                "loss/origin": loss.clone().detach(),
                **self.get_loss_by_buckets(timesteps, loss),
                "loss_t2i/total": image_loss,
                "loss_t2v/total": t2v_loss,
                "loss_i2v/total": i2v_loss,
                "loss_v2v/total": v2v_loss,
                "loss_i2v_last/total": i2v_last_loss,
                **self.get_loss_by_buckets(
                    timesteps[video_batch_size:], image_batch_loss, "loss_t2i"
                ),
                **self.get_loss_by_buckets(
                    task_batch_timesteps[0], task_batch_losses[0], "loss_t2v"
                ),
                **self.get_loss_by_buckets(
                    task_batch_timesteps[1], task_batch_losses[1], "loss_i2v"
                ),
                **self.get_loss_by_buckets(
                    task_batch_timesteps[2], task_batch_losses[2], "loss_v2v"
                ),
                **self.get_loss_by_buckets(
                    task_batch_timesteps[3], task_batch_losses[3], "loss_i2v_last"
                ),
                "video/t2v_ratio": t2v_ratio,
                "video/i2v_ratio": i2v_ratio,
                "video/v2v_ratio": v2v_ratio,
                "video/i2v_last_ratio": i2v_last_ratio,
                "video/batch_size_world": world_video_batch_size,
                "image/batch_size_world": world_image_batch_size,
            },
            {
                "latents": latents,
                "latents_pred": latents_pred,
                "latents_noised": latents_noised,
                "latents_shapes": latents_shapes,
                "latents_cond": latents_cond,
                "timesteps": timesteps,
            },
        )

    def get_edit_latents_statistics(self, results, inputs):
        batch_total_seq_len = results["latents"].size(0)

        item_latents_shapes = results["latents_shapes"]
        target_latents_shapes = results["target_latents_shapes"]
        target_latents = results["target_latents"].split(target_latents_shapes.prod(-1).tolist())
        pt, ph, pw = _triple(self.config.dit.model.patch_size)
        return {
            "latents/edit_target_mean": [latent.mean() for latent in target_latents],
            "latents/edit_target_std": [latent.std() for latent in target_latents],
            "latents/seq_len": batch_total_seq_len,
            "latents/seq_len_attn": sum(
                [
                    math.ceil(t / pt) * (h // ph) * (w // pw)
                    for t, h, w in item_latents_shapes.tolist()
                ]
            ),
        }

    @torch.no_grad()
    def validation(self, step, video_batch, image_batch, results):
        assert self.use_offline_emb
        self.logger.info(f"Enter Validation: {step}")

        max_batch_size = self.config.validation.max_batch_size

        # Use VAE latents from results to calculate shapes.
        # Split and limit image and video to max_batch_size.
        total_latents = na.unflatten(results["latents"], results["latents_shapes"])
        video_latents = total_latents[: len(video_batch)][:max_batch_size]
        image_latents = total_latents[len(video_batch) :][:max_batch_size]

        video_batch = video_batch[:max_batch_size]
        image_batch = image_batch[:max_batch_size]

        # Inference video.
        video_noises = [torch.randn_like(latent) for latent in video_latents]
        video_noises = sync_data(video_noises, 0, name="video_noises")
        video_noises = [noise.to(get_device()) for noise in video_noises]
        video_conditions = [self.get_condition(latent, task="t2v") for latent in video_latents]

        video_texts_pos = [
            list(map(lambda x: x.to(get_device()), sample["text_emb"])) for sample in video_batch
        ]
        video_texts_neg = [self.text_null_embedding] * len(video_texts_pos)
        clip_n_frames = [sample["clip_n_frames"] for sample in video_batch]
        video_samples = self.inference(
            noises=video_noises,
            conditions=video_conditions,
            texts_pos=video_texts_pos,
            texts_neg=video_texts_neg,
            clip_n_frames=clip_n_frames,
        )

        # Inference image.
        image_noises = [torch.randn_like(latent) for latent in image_latents]
        image_noises = sync_data(image_noises, 0, name="image_noises")
        image_noises = [noise.to(get_device()) for noise in image_noises]
        image_conditions = [self.get_condition(latent, task="t2i") for latent in image_latents]
        image_texts_pos = [
            list(map(lambda x: x.to(get_device()), sample["text_emb"].unsqueeze(0)))
            for sample in image_batch
        ]
        clip_n_frames = [(1,)] * len(image_batch)
        image_texts_neg = [self.text_null_embedding] * len(image_texts_pos)
        image_samples = self.inference(
            noises=image_noises,
            conditions=image_conditions,
            texts_pos=image_texts_pos,
            texts_neg=image_texts_neg,
            clip_n_frames=clip_n_frames,
        )
        image_samples = [
            rearrange(sample, "c h w -> c 1 h w") if sample.ndim == 3 else sample
            for sample in image_samples
        ]

        self.writer.log_videos(
            step=step,
            videos={
                "image/validation": image_samples,
                "video/validation": video_samples,
            },
            captions={
                "image/validation": [sample["text"] for sample in image_batch],
                "video/validation": [sample["text"] for sample in video_batch],
            },
            value_range=(-1, 1),
            value_format="NCTHW",
            fps=self.config.writer.settings.fps,
        )

    # @torch.no_grad()
    # def text_encode(
    #     self, texts: List[str], special_tokens: None, return_token_ids: bool = False
    # ) -> Tuple[Union[Tensor, List[Tensor]], Union[Tensor, List[Tensor]]]:
    #     # Text encoder forward.
    #     text_outputs = self.text_encoder(texts, special_tokens)
    #     # Convert to nadit input format.
    #     if isinstance(text_outputs.embeddings, list):
    #         text_embeds = [e[m] for e, m in zip(text_outputs.embeddings, text_outputs.masks)]
    #         text_shapes = [m.sum(-1).unsqueeze(-1) for m in text_outputs.masks]
    #     else:
    #         text_embeds = text_outputs.embeddings[text_outputs.masks]
    #         text_shapes = text_outputs.masks.sum(-1).unsqueeze(-1)
    #     # Return flattened embeddings and shapes.
    #     if return_token_ids:
    #         return text_embeds, text_shapes, text_outputs.input_token_ids
    #     else:
    #         return text_embeds, text_shapes

    @torch.no_grad()
    def inference(
        self,
        noises: List[Tensor],
        conditions: List[Tensor],
        texts_pos: Union[List[Tuple[str]], List[Tuple[Tensor]]],
        texts_neg: Union[List[str], List[Tensor]],
        clip_n_frames: List[Tuple[int]],
        cfg_scale: Optional[float] = None,
    ) -> List[Tensor]:
        assert (
            len(noises)
            == len(conditions)
            == len(texts_pos)
            == len(texts_neg)
            == len(clip_n_frames)
        )
        batch_size = len(noises)

        # Return if empty.
        if batch_size == 0:
            return []

        # Set cfg scale
        if cfg_scale is None:
            cfg_scale = self.config.diffusion.cfg.scale

        shot_vid_shapes = []
        for i in range(len(texts_pos)):
            f, h, w, _ = noises[i].size()
            assert sum(clip_n_frames[i]) == f
            shot_vid_shapes.extend(list(map(lambda n: [n, h, w], clip_n_frames[i])))
        shot_vid_shapes = torch.tensor(shot_vid_shapes, dtype=torch.long).to(get_device())

        # Text embeddings.
        text_pos_embeds, text_neg_embeds = [], []
        shot_text_pos_shapes, shot_text_neg_shapes = [], []
        num_shots = []
        for i in range(len(texts_pos)):
            if isinstance(texts_neg[i], str):
                embed, _ = self.text_encode([texts_neg[i]])
            else:
                embed = texts_neg[i]
            text_neg_embeds.append(torch.cat([embed] * len(clip_n_frames[i])))
            shot_text_neg_shapes.extend([[embed.size(0)]] * len(clip_n_frames[i]))

            if isinstance(texts_pos[i][0], str):
                embed, embed_shape = self.text_encode(texts_pos[i])
                embed = na.unflatten(embed, embed_shape)
            else:
                embed = texts_pos[i]
            shot_text_pos_shapes.extend(list(map(lambda x: [x.size(0)], embed)))
            assert len(embed) == len(clip_n_frames[i])
            text_pos_embeds.append(torch.cat(embed))
            num_shots.append(len(texts_pos[i]))

        text_pos_embeds, text_pos_shapes = na.flatten(text_pos_embeds)
        text_neg_embeds, text_neg_shapes = na.flatten(text_neg_embeds)
        num_shots = torch.tensor(num_shots, dtype=torch.long).to(get_device())
        shot_text_pos_shapes = torch.tensor(shot_text_pos_shapes, dtype=torch.long).to(
            get_device()
        )
        shot_text_neg_shapes = torch.tensor(shot_text_neg_shapes, dtype=torch.long).to(
            get_device()
        )

        # Flatten.
        latents, latents_shapes = na.flatten(noises)
        latents_cond, _ = na.flatten(conditions)

        # Enter eval mode.
        was_training = self.dit.training
        self.dit.eval()

        # Sampling.
        latents = self.sampler.sample(
            x=latents,
            f=lambda args: classifier_free_guidance_dispatcher(
                pos=lambda: self.dit(
                    vid=torch.cat([args.x_t, latents_cond], dim=-1),
                    txt=text_pos_embeds,
                    vid_shape=latents_shapes,
                    shot_vid_shape=shot_vid_shapes,
                    txt_shape=text_pos_shapes,
                    shot_txt_shape=shot_text_pos_shapes,
                    timestep=args.t.repeat(batch_size),
                    num_shots=num_shots,
                ).vid_sample,
                neg=lambda: self.dit(
                    vid=torch.cat([args.x_t, latents_cond], dim=-1),
                    txt=text_neg_embeds,
                    vid_shape=latents_shapes,
                    shot_vid_shape=shot_vid_shapes,
                    txt_shape=text_neg_shapes,
                    shot_txt_shape=shot_text_neg_shapes,
                    timestep=args.t.repeat(batch_size),
                    num_shots=num_shots,
                ).vid_sample,
                scale=(
                    cfg_scale
                    if (args.i + 1) / len(self.sampler.timesteps)
                    <= self.config.diffusion.cfg.get("partial", 1)
                    else 1.0
                ),
                rescale=self.config.diffusion.cfg.rescale,
            ),
        )

        # Exit eval mode.
        self.dit.train(was_training)

        # Unflatten.
        latents = na.unflatten(latents, latents_shapes)

        # Vae decode.
        samples = self.vae_decode(latents)
        return samples

    @torch.no_grad()
    def inference_jsonl(
        self,
        noises: List[Tensor],
        conditions: List[Tensor],
        texts_pos: Union[List[Tuple[str]], List[Tuple[Tensor]]],
        texts_neg: Union[List[str], List[Tensor], List[Tuple[Tensor]]],
        clip_n_frames: List[Tuple[int]],
        cfg_scale: Optional[float] = None,
        neg_clip_n_frames: Optional[List[Tuple[int]]] = None,
    ) -> List[Tensor]:
        assert (
            len(noises)
            == len(conditions)
            == len(texts_pos)
            == len(texts_neg)
            == len(clip_n_frames)
        )
        batch_size = len(noises)

        # Return if empty.
        if batch_size == 0:
            return []

        # Set cfg scale
        if cfg_scale is None:
            cfg_scale = self.config.diffusion.cfg.scale

        shot_vid_shapes = []
        for i in range(len(texts_pos)):
            f, h, w, _ = noises[i].size()
            assert sum(clip_n_frames[i]) == f
            shot_vid_shapes.extend(list(map(lambda n: [n, h, w], clip_n_frames[i])))
        shot_vid_shapes = torch.tensor(shot_vid_shapes, dtype=torch.long).to(get_device())

        if neg_clip_n_frames is None:
            neg_clip_n_frames = clip_n_frames
            shot_neg_vid_shapes = shot_vid_shapes
        else:
            shot_neg_vid_shapes = []
            for i in range(len(texts_pos)):
                f, h, w, _ = noises[i].size()
                assert sum(neg_clip_n_frames[i]) == f
                shot_neg_vid_shapes.extend(list(map(lambda n: [n, h, w], neg_clip_n_frames[i])))
            shot_neg_vid_shapes = torch.tensor(shot_neg_vid_shapes, dtype=torch.long).to(
                get_device()
            )

        # Text embeddings.
        text_pos_embeds, text_neg_embeds = [], []
        shot_text_pos_shapes, shot_text_neg_shapes = [], []
        num_shots, neg_num_shots = [], []
        for i in range(len(texts_pos)):
            if isinstance(texts_neg[i], str):
                embed, _ = self.text_encode([texts_neg[i]])
            else:
                embed = texts_neg[i]
            if not torch.is_tensor(texts_neg[i][0]):
                text_neg_embeds.append(torch.cat([embed] * len(neg_clip_n_frames[i])))
                shot_text_neg_shapes.extend([[embed.size(0)]] * len(neg_clip_n_frames[i]))
            else:
                assert len(embed) == len(neg_clip_n_frames[i])
                text_neg_embeds.append(torch.cat(embed))
                shot_text_neg_shapes.extend([[x.size(0)] for x in embed])

            if isinstance(texts_pos[i][0], str):
                embed, embed_shape = self.text_encode(texts_pos[i])
                embed = na.unflatten(embed, embed_shape)
            else:
                embed = texts_pos[i]
            shot_text_pos_shapes.extend(list(map(lambda x: [x.size(0)], embed)))
            assert len(embed) == len(clip_n_frames[i])
            text_pos_embeds.append(torch.cat(embed))

            num_shots.append(len(clip_n_frames[i]))
            neg_num_shots.append(len(neg_clip_n_frames[i]))

        text_pos_embeds, text_pos_shapes = na.flatten(text_pos_embeds)
        text_neg_embeds, text_neg_shapes = na.flatten(text_neg_embeds)
        num_shots = torch.tensor(num_shots, dtype=torch.long).to(get_device())
        neg_num_shots = torch.tensor(neg_num_shots, dtype=torch.long).to(get_device())
        shot_text_pos_shapes = torch.tensor(shot_text_pos_shapes, dtype=torch.long).to(
            get_device()
        )
        shot_text_neg_shapes = torch.tensor(shot_text_neg_shapes, dtype=torch.long).to(
            get_device()
        )

        # Flatten.
        latents, latents_shapes = na.flatten(noises)
        latents_cond, _ = na.flatten(conditions)

        # Enter eval mode.
        was_training = self.dit.training
        self.dit.eval()

        # Sampling.
        latents = self.sampler.sample(
            x=latents,
            f=lambda args: classifier_free_guidance_dispatcher(
                pos=lambda: self.dit(
                    vid=torch.cat([args.x_t, latents_cond], dim=-1),
                    txt=text_pos_embeds,
                    vid_shape=latents_shapes,
                    shot_vid_shape=shot_vid_shapes,
                    txt_shape=text_pos_shapes,
                    shot_txt_shape=shot_text_pos_shapes,
                    timestep=args.t.repeat(batch_size),
                    num_shots=num_shots,
                ).vid_sample,
                neg=lambda: self.dit(
                    vid=torch.cat([args.x_t, latents_cond], dim=-1),
                    txt=text_neg_embeds,
                    vid_shape=latents_shapes,
                    shot_vid_shape=shot_neg_vid_shapes,
                    txt_shape=text_neg_shapes,
                    shot_txt_shape=shot_text_neg_shapes,
                    timestep=args.t.repeat(batch_size),
                    num_shots=neg_num_shots,
                ).vid_sample,
                scale=(
                    cfg_scale
                    if (args.i + 1) / len(self.sampler.timesteps)
                    <= self.config.diffusion.cfg.get("partial", 1)
                    else 1.0
                ),
                rescale=self.config.diffusion.cfg.rescale,
            ),
        )

        # Exit eval mode.
        self.dit.train(was_training)

        # Unflatten.
        latents = na.unflatten(latents, latents_shapes)

        # Vae decode.
        samples = self.vae_decode(latents)
        return samples

    @torch.no_grad()
    def vae_decode(self, latents: List[Tensor]) -> List[Tensor]:
        # latents: each [t,h,w,c]
        samples = []
        if len(latents) > 0:
            device = get_device()
            dtype = getattr(torch, self.config.vae.dtype)
            scale = self.config.vae.scaling_factor
            shift = self.config.vae.get("shifting_factor", 0.0)

            if isinstance(scale, ListConfig):
                scale = torch.tensor(scale, device=device, dtype=dtype)
            if isinstance(shift, ListConfig):
                shift = torch.tensor(shift, device=device, dtype=dtype)

            latents = [rearrange(latent, "t h w c -> c t h w") for latent in latents]

            # wan vae scale inside
            samples = self.vae.decode(latents)
            # Vae process by each group.
            # for latent in latents:
            #     latent = latent.to(device, dtype)
            #     latent = latent / scale + shift
            #     latent = rearrange(latent, "t h w c -> c t h w")
            #     # latent = latent.squeeze(2)

            #     if hasattr(self.vae, "postprocess"):
            #         sample = self.vae.postprocess(sample)
            #     samples.append(sample)

            # Ungroup back to individual sample with the original order.
            # if self.config.vae.grouping:
            #     samples = na.unpack(samples, indices)
            # else:
            #     # samples = [sample.squeeze(0) for sample in samples]
            #     samples = samples

        return samples

    def prepare_t2x_input_warp(self, step: int, video_batch, image_batch, t2v_step_num: int):
        if self.use_offline_emb:
            for sample in video_batch:
                sample["text_emb"] = list(sample["text_emb"].split(sample["text_emb_len"]))
            for sample in image_batch:
                sample["text_emb"] = [sample["text_emb"]]

            if len(image_batch) > 0:
                if "latent" not in image_batch[0] or "fake_latent" in image_batch[0]:
                    self.logger.debug(
                        f"Start image vae online compute for step {step},"
                        f"n_img={len(image_batch)}, n_video={len(video_batch)}"
                    )

                    images = [sample["image"].unsqueeze(1) for sample in image_batch]
                    latents = self.vae_encode(images)

                    for sample, latent in zip(image_batch, latents, strict=True):
                        sample["latent"] = latent
                    self.logger.debug(
                        f"Finish image vae online compute for step {step},"
                        f"n_img={len(image_batch)}, n_video={len(video_batch)}"
                    )
                else:
                    image_batch = self.vae_sample(image_batch)
            if len(video_batch) > 0:
                if all([not sample.get("fake_latent", False) for sample in video_batch]):
                    # all samples have offline-latent
                    video_batch = self.vae_sample(video_batch)
                else:
                    # online vae
                    # frames: shape=[C,T,H,W]
                    online_samples = [sample["frames"] for sample in video_batch]

                    online_latents = self.vae_encode(online_samples)
                    for video_sample, latent in zip(video_batch, online_latents, strict=True):
                        video_sample["latent"] = latent

        if self.force_compute_text_emb:
            self.logger.debug(
                f"Start text_encoder online compute for step {step},"
                f"n_img={len(image_batch)}, n_video={len(video_batch)}"
            )
        if video_batch:
            for sample in video_batch:
                sample['_shared_random'] = random.random()

        for batch, caption_func in [
            (image_batch, lambda s: s["online_caption"]),
            (video_batch, lambda s: s["online_caption"][0] + s["online_caption"][1]),
        ]:
            if batch:
                texts = []
                for sample in batch:
                    rand_val = sample.get('_shared_random', random.random())
                    text = caption_func(sample) if rand_val >= self.config.text.dropout else ""
                    texts.append(text)
                context = self.text_encoder(texts, get_device())
                for sample, text_emb in zip(batch, context):
                    sample["text_emb"] = text_emb

        for batch, caption_func in [
            (video_batch, lambda s: s["online_caption"][0]),
        ]:
            if batch:
                texts = []
                for sample in batch:
                    rand_val = sample['_shared_random']
                    text = caption_func(sample) if rand_val >= self.config.text.dropout else ""
                    texts.append(text)
                context = self.text_encoder(texts, get_device())
                for sample, text_emb in zip(batch, context):
                    sample["text_emb_first_frame"] = text_emb
        
        for batch, caption_func in [
            (image_batch, lambda s: s["online_caption"]),
        ]:
            if batch:
                texts = []
                for sample in batch:
                    rand_val = sample.get('_shared_random', random.random())
                    text = caption_func(sample) if rand_val >= self.config.text.dropout else ""
                    if len(text) > 0:
                        texts.append(text + " " + random.choice(["镜头静止。", "The camera remains still."]))
                    else:
                        texts.append(text + random.choice(["镜头静止。", "The camera remains still."]))
                context = self.text_encoder(texts, get_device())
                for sample, text_emb in zip(batch, context):
                    sample["text_emb_still"] = text_emb

        # Get t2v data statistics.
        stats_data = self.get_data_statistics(video_batch, image_batch)
        self.metrics_avg_accumulator.add(**stats_data["avg"])
        self.metrics_min_accumulator.add(**stats_data["min"])
        self.metrics_max_accumulator.add(**stats_data["max"])

        # Set seed for prepare_input
        if self.config.data.get("use_m_dataloader", False):
            if self.config.data.get("prefetch_batches", 1) > 1:
                data_iterationse = self.databalancer.iteration
            else:
                if self.config.data.get("video"):
                    data_iterationse = self.datamixer.video_dataset.iteration

                elif self.config.data.get("image"):
                    data_iterationse = self.datamixer.image_dataset.iteration
                else:
                    assert False
            set_seed(
                self.seed + self.dp_group_size * data_iterationse + self.dp_rank,
                same_across_ranks=True,
            )

        # Prepare inputs.
        with enable_flops_accumulate():
            inputs = self.prepare_input(video_batch, image_batch, step, t2v_step_num)

        return inputs

    @log_on_entry
    @log_runtime
    def save_checkpoint(self, step, blocking=False):
        super().save_checkpoint(step, blocking)

        if hasattr(self, "edit_dataloader"):
            self.persistence.save_dataloaders(
                step=step,
                name="edit",
                states=self.edit_dataloader.get_state_dict(),
                blocking=blocking,
            )