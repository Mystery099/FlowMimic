"""VideoParquetDatasetSingleShotWanEditOutpaintRegion (paper §3.6, Video Expanding / Inpaint/ Outpaint / I2V Task).
"""
import io
import json
import pickle
import traceback
from typing import Any, Callable, List, Literal, Optional
import decord
import numpy as np
import torch
from einops import rearrange
from PIL import Image
from torch import nn
from torchvision.transforms.functional import to_tensor


import random
from common.logger import get_logger
from common.seed import local_seed
from data.mogao.common.parquet_dataset import ParquetDataset
from data.text.samplers.sampler import TextFrequencySampler, TextProbabilitySampler, TextSampler
from data.video.samplers.frames import AllFrameSampler, FrameSampler


class VideoParquetDatasetSingleShotWanEditInpaintingExpandingI2V(ParquetDataset): 
    """
    Video parquet dataset.

    Arguments:
        path: a directory path that contains *.parquet files.
        video_frame_sampler: a callable function to sample frames from video.
        video_transform: a callable function to perform transformation on video.
        text_transform: a callable function to perform transformation on text.
        seed: seed for deterministic sampling. If None, just random.
        partition: partition strategy. Split by *.parquet file or by row groups in each file.
        infinite: If True, data will be returned infinitely.
        use_offline_emb: If True, load latent/text_emb from offline dataset.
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
        *,
        video_frame_sampler: FrameSampler = AllFrameSampler(),
        video_transform: Callable[[torch.Tensor], Any] = nn.Identity(),
        text_sampler: TextSampler = TextFrequencySampler(),
        text_predicate: Optional[Callable[[Any], Any]] = None,
        text_transform: Callable[[str], Any] = nn.Identity(),
        system_prompt_sampler: TextSampler = TextProbabilitySampler(),
        use_offline_emb: bool = False,
        latent_channels: int = 4,
        system_prompt_prob: float = 0.0,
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
        self.video_frame_sampler = video_frame_sampler
        self.video_transform = video_transform
        self.text_sampler = text_sampler
        self.text_transform = text_transform
        self.system_prompt_sampler = system_prompt_sampler
        self.logger = get_logger(self.__class__.__name__)
        self.use_offline_emb = use_offline_emb
        self.system_prompt_prob = system_prompt_prob
        self.latent_channels = latent_channels
        self.text_predicate = text_predicate
        # self.txt_in_dim = txt_in_dim

        self.force_compute_text_emb = kwargs.get("force_compute_text_emb", False)
        self.vae_dict_identifier = kwargs.get("vae_dict_identifier", "wan2_1_640p_12fps_vae_dict")
        self.decode_raw_frames = kwargs["dataset_cfg"].get("decode_raw_frames", False)
        self.use_fake_video_latents = kwargs["dataset_cfg"].get("use_fake_video_latents", False)

        self.edit_text_dropout = kwargs["edit_text_dropout"]
        self.input_text_dropout = kwargs["input_text_dropout"]
        self.output_text_dropout = kwargs["output_text_dropout"]

    def random_crop_latent(self, latent: torch.Tensor, min_ratio: float = 0.5, max_ratio: float = 0.95) -> torch.Tensor:
        f, h, w, c = latent.shape
        if h < 2 or w < 2:
            return None
        
        crop_mode = random.choice(['random', 'fixed_width', 'fixed_height'])
        if crop_mode == 'random':
            min_ratio = max(0.1, min(1.0, min_ratio))
            max_ratio = max(min_ratio, min(1.0, max_ratio))
            
            crop_h_ratio = random.uniform(min_ratio, max_ratio)
            crop_h = int(h * crop_h_ratio)
            
            crop_w_ratio = random.uniform(min_ratio, max_ratio)
            crop_w = int(w * crop_w_ratio)
            
            crop_h = max(2, crop_h)  
            crop_w = max(2, crop_w)
            crop_h = (crop_h // 2) * 2
            crop_w = (crop_w // 2) * 2
            max_top = h - crop_h
            max_left = w - crop_w
            if max_top < 0 or max_left < 0:
                return None
            top = random.randint(0, max_top)
            left = random.randint(0, max_left)
            top = (top // 2) * 2
            left = (left // 2) * 2
            bottom = top + crop_h
            right = left + crop_w
            cropped_latent = latent[:, top:bottom, left:right, :]
            
        elif crop_mode == 'fixed_width':
            crop_w_ratio = random.uniform(1/5, 1/3)
            crop_w = int(w * crop_w_ratio)
            crop_w = max(2, crop_w) 
            crop_w = (crop_w // 2) * 2
            left = (w - crop_w) // 2
            left = (left // 2) * 2
            right = left + crop_w
            top = 0
            bottom = h
            cropped_latent = latent[:, top:bottom, left:right, :] 
        elif crop_mode == 'fixed_height':
            crop_h_ratio = random.uniform(1/5, 1/3)
            crop_h = int(h * crop_h_ratio)
            crop_h = max(2, crop_h) 
            crop_h = (crop_h // 2) * 2
            top = (h - crop_h) // 2
            top = (top // 2) * 2
            bottom = top + crop_h
            left = 0
            right = w
            cropped_latent = latent[:, top:bottom, left:right, :]
        _, h_out, w_out, _ = cropped_latent.shape
        if h_out % 2 != 0 or w_out % 2 != 0:
            return None
        return cropped_latent
    

    def __iter__(self):
        seed = self.seed

        for sample in super().__iter__():
            sample_dataset_state = sample["dataset_state"]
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
                results = {}
                rng = np.random.default_rng(seed=seed)

                assert self.use_offline_emb

                if not sample.get("is_valid", True) or sample["caption_dict"] is None:
                    self.logger.debug(f"Skip invalid sample: {sample['uid']}.")
                    continue
                sample["sft_extra_info"] = {}
                sample["data_name"] = sample_dataset_state.name
                caption_dict = json.loads(sample["caption_dict"])

                if "image_cn_caption" in caption_dict and "video_cn_caption" in caption_dict:
                    caption_dict["caption_zh"] = [
                        caption_dict["image_cn_caption"]["text"],
                        caption_dict["video_cn_caption"]["text"],
                    ]
                if "image_en_caption" in caption_dict and "video_en_caption" in caption_dict:
                    caption_dict["caption_en"] = [
                        caption_dict["image_en_caption"]["text"],
                        caption_dict["video_en_caption"]["text"],
                    ]

                # caption
                with local_seed(seed):
                    sampled_text_keys = self.text_sampler(text=caption_dict).keys
                # is a list of [image_caption, video_caption]
                # make sure image/video captions are in the same language
                shot_caption = caption_dict[sampled_text_keys]
                assert (
                    isinstance(shot_caption, list) and len(shot_caption) == 2
                ), f"{sample['uid']}: wrong shot caption: {shot_caption}"
                results["text"] = ";".join(shot_caption)  # just for visualization

                estimate_token_len = [
                    len(cap) // 4 if "en" in sampled_text_keys else len(cap) // 1.6
                    for cap in shot_caption
                ]
                results["fake_txt_emb"] = True
                # fake text_emb just for workload balance
                text_embs = [
                    torch.empty(max(int(l), 1), 3584).type(torch.bfloat16)
                    for l in estimate_token_len
                ]
                results["text_emb"] = torch.cat(text_embs, dim=0)
                results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]

                if self.force_compute_text_emb:
                    results["online_caption"] = shot_caption

                # Record dataset_state for bitwise resume.
                results["dataset_state"] = sample_dataset_state

                if self.vae_dict_identifier in sample:
                    # wan2.1 vae offline vae_dict
                    wan_vae_dict = sample[self.vae_dict_identifier]
                    wan_vae_dict = pickle.loads(
                        pickle.loads(wan_vae_dict)["emb"]
                    ) 

                    latent = wan_vae_dict["latent"]
                    n_latent_frames = wan_vae_dict["frame_info"]["clip_n_latent_frames"][0]

                    if random.random() >= 0.1:
                        latent = rearrange(latent, "c f h w -> f h w c")
                        results["latent"] = latent  # not used
                        latents = [latent, latent[:1], latent]
                        results["latents"] = latents
                        results["clip_n_frames"] = [n_latent_frames, n_latent_frames]
                        results["num_items"] = 3
                        results["task_id"] = 1
                        input_caption = (
                            (shot_caption[0] + shot_caption[1])
                            if rng.random() > self.output_text_dropout
                            else ""
                        )
                        output_caption = (
                            (shot_caption[0] + shot_caption[1])
                            if rng.random() > self.output_text_dropout
                            else ""
                        )
                        results["ori_caption"] = [input_caption + " " + output_caption]
                        edit_caption_lst_inpaint_black = ["填充图1被黑色块遮挡的区域。", "生成图1被黑色块遮挡的区域。", "Fill the invisible black block region of image 1.", "Generate the invisible black block region of image 1."]  
                        edit_caption_inpaint_black = rng.choice(edit_caption_lst_inpaint_black) 
                        if random.random() < 0.9:
                            second_caption = edit_caption_inpaint_black + " " + shot_caption[0]
                        else:
                            second_caption = edit_caption_inpaint_black
                        edit_caption_lst = ["参考图2里对视频1首帧的编辑结果，生成以图2为首帧并对视频1进行完整编辑得到的视频。", 
                                "Referring to the editing result of the first frame of video 1 in image 2, generate a video with image 2 as the first frame and video 1 fully edited.",  
                                ]
                        edit_caption = rng.choice(edit_caption_lst)
                        if random.random() < 0.9:
                            caption = edit_caption + " " + output_caption
                        else:
                            caption = edit_caption
                        results["online_caption"] = [input_caption, second_caption if random.random() < 0.9 else "", edit_caption + " " + second_caption]
                        edit_caption_lst_ref_sin = ["参考图1，生成以图1为首帧的视频，保持和图1连贯。", "Based on image 1, generate a video that is consistent with image 1."]
                        edit_caption_ref_sin = rng.choice(edit_caption_lst_ref_sin)
                        # if random.random() < 0.1:
                        #     edit_caption_ref_sin = ""
                        if random.random() < 0.9:
                            caption_ref_sin = edit_caption_ref_sin + " " + output_caption if edit_caption_ref_sin else output_caption
                        else:
                            caption_ref_sin = edit_caption_ref_sin
                        results["online_caption_ref_sin"] = [shot_caption[0] if random.random() < 0.9 else "", caption_ref_sin]

                        
                        edit_caption_lst_inpaint_black = ["填充视频1被黑色块遮挡的区域。", "生成视频1被黑色块遮挡的区域。", "Fill the invisible black block region of video 1.", "Generate the invisible black block region of video 1."]   
                        edit_caption_inpaint_black = rng.choice(edit_caption_lst_inpaint_black)
                        # if random.random() < 0.1:
                        #     edit_caption_inpaint_black = ""
                        if random.random() < 0.9:
                            caption_inpaint_black = edit_caption_inpaint_black + " " + output_caption if edit_caption_inpaint_black else output_caption
                        else:
                            caption_inpaint_black = edit_caption_inpaint_black
                        results["online_caption_inpaint_black"] = [output_caption if random.random() < 0.9 else "", caption_inpaint_black]

                        results["outpaint_region"] = True
                    else:
                        latent = rearrange(latent, "c f h w -> f h w c")
                        results["latent"] = latent  # not used
                        cropped_latent = self.random_crop_latent(latent)
                        if cropped_latent is None:
                            continue
                        latents = [cropped_latent, latent]
                        results["latents"] = latents
                        results["clip_n_frames"] = [n_latent_frames, n_latent_frames]
                        results["num_items"] = 2
                        results["task_id"] = 1
                        input_caption = (
                            (shot_caption[0] + shot_caption[1])
                            if rng.random() > self.output_text_dropout
                            else ""
                        )
                        edit_caption_lst = [
                            "对图1进行扩图，扩图后画面的宽度和高度随机。",
                            "对图1进行扩图，图1的内容保持不变。",
                            "Expand the image 1, keep the content of image 1 unchanged.",
                            "Outpaint the image 1, keep the content of image 1 unchanged."
                        ]
                        edit_caption = (
                            rng.choice(edit_caption_lst) if rng.random() > self.edit_text_dropout else ""
                        )
                        output_caption = (
                            (shot_caption[0] + shot_caption[1])
                            if rng.random() > self.output_text_dropout
                            else ""
                        )
                        results["online_caption"] = [input_caption, edit_caption + output_caption]
                        results["expand_video"] = True
                    if n_latent_frames > 19:
                        # self.logger.debug(f"Skip long video sample: {sample['uid']}.")
                        continue
                else:
                    raise ValueError("no offline latent")

                results["uttid"] = sample["uid"]
                yield results
            except Exception as ex:
                # self.logger.warning(
                #     f"VideoParquetDatasetSingleShotWanEditInpaintingExpandingI2V got unexpected expcetion: {ex}\n"
                #     f"{traceback.format_exc()}"
                #     f" from {sample_dataset_state.shard}"
                # )
                continue

    @staticmethod
    def _decode_frames(frame_raw: List[bytes], frame_idx: List[int]):
        frames = []
        for idx in frame_idx:
            frame_byte = frame_raw[idx]
            with Image.open(io.BytesIO(frame_byte)) as frame:
                frame = frame.convert("RGB")
                frame = to_tensor(frame)
            frames.append(frame)
        frames = torch.stack(frames)
        return frames

    @staticmethod
    def _decode_video(video_data: bytes):
        buffer = io.BytesIO()
        buffer.write(video_data)
        buffer.seek(0)

        vr = decord.VideoReader(buffer, num_threads=1, ctx=decord.cpu(0))
        vr.seek(0)

        original_fps = vr.get_avg_fps()
        original_total_frames = vr._num_frame
        duration = original_total_frames / original_fps

        frames_info = {
            "fps": original_fps,
            "duration": duration,
            "clip_indices": [(0, original_total_frames)],
            "total_frames": original_total_frames,
        }

        return vr, frames_info
