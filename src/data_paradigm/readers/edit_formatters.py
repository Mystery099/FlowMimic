import io
import json
import pickle
import re
from itertools import chain
from typing import Any, Callable
import torch
from data.image.transforms.divisible_crop import DivisibleCrop
from data.image.transforms.na_resize import NaResize
from PIL import Image
from torchvision import transforms
from torch import nn
from torchvision.transforms.functional import to_tensor
import random
from common.logger import get_logger
import numpy as np
from data.interleaved_edit.bot_type_def import (
    GENERAL_DIFF_BOT_KEYS,
    MULTI_BOT_KEYS,
    SINGLE_TASK_BOT_KEYS,
)

logger = get_logger(__name__)


no_color_image_transform = transforms.Compose(
                            [
                                NaResize(
                                    resolution=640,
                                    mode="area",
                                    downsample_only=False,
                                ),
                                DivisibleCrop((16, 16)),
                            ]
                        )
        
def img_bytes_to_tensor(img_bytes, image_trans_func, use_color=True) -> torch.Tensor:
    img = Image.open(io.BytesIO(img_bytes))

    if not use_color:
        img = img.convert("L")
        img = to_tensor(img).type(torch.bfloat16) * 255
        img_tensor_ori = no_color_image_transform(img)
        img_tensor = torch.zeros_like(img_tensor_ori).clone()

        img_tensor[img_tensor_ori > 0.5] = 1
    else:
        img = img.convert("RGB")
        img = to_tensor(img).type(torch.bfloat16)  # [C, H, W]
        img_tensor = image_trans_func(img)
    assert (
        img_tensor.shape[1] >= 192 and img_tensor.shape[2] >= 192
    ), f"too small image {img_tensor.shape}"
    return img_tensor


class ImageItem:
    def __init__(self, image: torch.Tensor, loss_flag: bool, image_cond_mask: bool = None):
        self.image = image
        self.loss_flag = loss_flag
        self.image_cond_mask = image_cond_mask


class BaseFormatter:
    def __init__(
        self,
        image_transform: Callable[[torch.Tensor], Any] = nn.Identity(),
        edit_text_dropout: float = 0.1,
        input_text_dropout: float = 0.5,
        output_text_dropout: float = 0.5,
        edit_image_cond_dropout: float = 0.05,  # not used
        **kwargs,
    ):
        self.edit_text_dropout = edit_text_dropout
        self.edit_image_cond_dropout = edit_image_cond_dropout
        self.input_text_dropout = input_text_dropout
        self.output_text_dropout = output_text_dropout

        self.image_transform = image_transform

    def drop_io_edit_text(self, rng, processed_items):
        keep_text_input = rng.random() >= self.input_text_dropout
        keep_text_output = rng.random() >= self.output_text_dropout
        keep_text_edit = rng.random() >= self.edit_text_dropout

        edit_caption = processed_items[-3]
        output_caption_ori = processed_items[-2]
        # for i in range(1, len(processed_items) - 3, 2):
        #     if not rng.random() >= self.input_text_dropout:
        #         processed_items[i] = ""
        # if not keep_text_output:
        #     processed_items[-2] = ""
        # if not keep_text_edit:
            # processed_items[-3] = ""
        return processed_items, edit_caption, output_caption_ori

    def __call__(self, data_dict, rng):
        interleaved_list, image_cond_mask, edit_tags, id_preserve, edit_caption, output_caption_ori, custom_tags = self.general_edit(
            data_dict, rng
        )

        if len(interleaved_list) < 5:
            if "accessory" in custom_tags:
                items_image = []
                for i in range(0, len(interleaved_list) - 1):
                    items_image.append(
                        ImageItem(
                            image=img_bytes_to_tensor(interleaved_list[i], self.image_transform),
                            loss_flag=False,
                            image_cond_mask=image_cond_mask,
                        ))
                caption_lst = interleaved_list[-1]
                items = items_image + caption_lst
            else:
                items_image = []
                for i in range(0, len(interleaved_list) - 2):
                    items_image.append(
                        ImageItem(
                            image=img_bytes_to_tensor(interleaved_list[i], self.image_transform),
                            loss_flag=False,
                            image_cond_mask=image_cond_mask,
                        ))
                items_image.append(
                        ImageItem(
                            image=img_bytes_to_tensor(interleaved_list[-2], self.image_transform, use_color=False),
                            loss_flag=False,
                            image_cond_mask=image_cond_mask,
                        ))
                caption_lst = interleaved_list[-1]
                input_caption = caption_lst[0]

                if len(caption_lst) > 4:
                    output_caption = caption_lst[2]
                    # output_caption = input_caption
                    output_caption_ori = caption_lst[2]
                    input_caption = ""
                    sense_text = caption_lst[4]
                else:
                    output_caption = caption_lst[1]
                    sense_text = caption_lst[3]
                items = [items_image[0], input_caption, edit_caption, output_caption, items_image[1], sense_text, items_image[-1]]

        
        else:
            n = len(interleaved_list)
            items = []
            for i in range(0, n - 3, 2):
                # ref inputs & input caption
                items.append(
                    ImageItem(
                        image=img_bytes_to_tensor(interleaved_list[i], self.image_transform),
                        loss_flag=False,
                        image_cond_mask=image_cond_mask,
                    )
                )
                items.append(interleaved_list[i + 1])  # raw text string

            output_caption = interleaved_list[-3]  # edit caption
            output_caption = output_caption + interleaved_list[-2]
            items.append(output_caption)
            # output image
            items.append(
                ImageItem(
                    image=img_bytes_to_tensor(interleaved_list[-1], self.image_transform),
                    loss_flag=True,
                    image_cond_mask=None,
                )
            )

        return items, edit_tags, edit_caption, output_caption_ori, custom_tags

    def general_edit(self, data_dict, rng):
        raise NotImplementedError

    @staticmethod
    def get_valid_image_caption(_caption_dict, image_caption_key, candidates_keys):
        if image_caption_key in _caption_dict:
            return _caption_dict[image_caption_key]
        for key in candidates_keys:
            if key in _caption_dict:
                return _caption_dict[key]
        return None

    @staticmethod
    def get_valid_image_caption_key(_caption_dict, image_caption_key, candidates_keys):
        if image_caption_key in _caption_dict:
            return image_caption_key
            # return _caption_dict[image_caption_key]
        for key in candidates_keys:
            if key in _caption_dict:
                # return _caption_dict[key]
                return key
        return None

    @staticmethod
    def get_image_binary(image_mapping, interleave_array):
        images, urls = [], []
        for it in interleave_array:
            if it.startswith("tos://"):
                images.append(image_mapping[it])
                urls.append(it)
        return images, urls

    @staticmethod
    def maybe_interleave_image_caption(
        caption_dict,
        edit_caption_key,
        image_uid,
        image_meta_caption=None,
        interleave_uid=None,
    ):
        image_captions = caption_dict[edit_caption_key]
        image_captions = image_captions.get("image_caption", None)
        image_caption_ = None
        if image_captions is not None:
            image_caption_ = image_captions.get(image_uid, None)
            if image_caption_ is None:
                keys = image_captions.keys()
                for k in keys:
                    if image_uid in k:
                        image_caption_ = image_captions[k]
        if image_caption_ is not None:
            return image_caption_
        elif image_meta_caption is not None:
            return image_meta_caption
        else:
            raise ValueError(
                # f"[EDIT empty image caption]: can't find image caption, image uid: {image_uid}, interleave uid {interleave_uid}, interleave caption_dict {caption_dict}"
                f""
            )

class SingleRefFormatter(BaseFormatter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.tmp_o = kwargs.get("data_name", None)
        self.caption_version = kwargs.get("caption_version", "v2")  # no use

        self.io_caption_mode = kwargs.get("io_caption_mode", "random_pair")
        self.tag_prior = kwargs.get("tag_prior", None)
        assert self.tag_prior in ["局部编辑", "全局编辑", "unknown", None]

    def is_non_training_root_node(self, root_node, list_length=1):
        element_dtype_array = root_node["element_dtype_array"]
        contain_txt = "text" in element_dtype_array
        return contain_txt and list_length > 1 and root_node["batch_from_str"] == "origin"

    def get_caption(self, rng, local_global_task, caption_dict, item, image_meta_dict):
        valid_bot_type = local_global_task 
        if set(GENERAL_DIFF_BOT_KEYS[valid_bot_type][0]).isdisjoint(caption_dict.keys()):
            exist_tasks = [
                k
                for k in GENERAL_DIFF_BOT_KEYS.keys()
                if not set(GENERAL_DIFF_BOT_KEYS[k][0]).isdisjoint(caption_dict.keys())
            ]
            valid_bot_type = exist_tasks[0]

        input_caption_ind = -1
        output_caption_ind = -1
        edit_caption_ind = -1
        valid_indices = [
            i for i, k in enumerate(GENERAL_DIFF_BOT_KEYS[valid_bot_type][0]) if k in caption_dict
        ]
        if self.io_caption_mode == "random":
            input_caption_ind = rng.choice([0, 1])
            output_caption_ind = rng.choice([0, 1])
            edit_caption_ind = rng.choice([0, 1])
        elif self.io_caption_mode == "output_general":
            input_caption_ind = rng.choice([0, 1])
            output_caption_ind = 0
            edit_caption_ind = rng.choice([0, 1])
        elif self.io_caption_mode == "random_pair":
            input_caption_ind = rng.choice([0, 1])
            output_caption_ind = input_caption_ind
            edit_caption_ind = input_caption_ind
        elif self.io_caption_mode == "v21_v3":
            input_caption_ind = rng.choice(valid_indices)
            output_caption_ind = input_caption_ind
            edit_caption_ind = input_caption_ind
        elif self.io_caption_mode == "v22":
            input_caption_ind = rng.choice([4, 5])
            output_caption_ind = input_caption_ind
            edit_caption_ind = input_caption_ind

        valid_caption_keys = [GENERAL_DIFF_BOT_KEYS[valid_bot_type][0][i] for i in valid_indices]
        valid_detailed_caption_keys = [k for k in valid_caption_keys if "detailed" in k]
        if len(valid_detailed_caption_keys) > 0:
            detailed_ind = GENERAL_DIFF_BOT_KEYS[valid_bot_type][0].index(
                valid_detailed_caption_keys[0]
            )
            detailed_edit_caption = caption_dict[
                GENERAL_DIFF_BOT_KEYS[valid_bot_type][0][detailed_ind]
            ]["user_des"]
            if re.search(r'["\'“”]', detailed_edit_caption):
                input_caption_ind = detailed_ind
                output_caption_ind = input_caption_ind
                edit_caption_ind = output_caption_ind
                logger.debug(
                    f"force to detailed caption, uid: {item['uid']}, caption_key={GENERAL_DIFF_BOT_KEYS[valid_bot_type][0][detailed_ind]}, {detailed_edit_caption=}"
                )

        input_caption_key = GENERAL_DIFF_BOT_KEYS[valid_bot_type][1][input_caption_ind]
        output_caption_key = GENERAL_DIFF_BOT_KEYS[valid_bot_type][1][output_caption_ind]
        edit_caption_key = GENERAL_DIFF_BOT_KEYS[valid_bot_type][0][edit_caption_ind]
        edit_unchange_caption_key = GENERAL_DIFF_BOT_KEYS[valid_bot_type][2]
        if edit_caption_key not in caption_dict:
            raise ValueError(
                # f"invalid data: {item['uid']} task={local_global_task} from {item['data_source_array']}. \n"
                # f"edit_caption_key {edit_caption_key} not in {caption_dict.keys()}"
                f""
            )

        en_edit_caption_key = edit_caption_key.replace("diff_", "diff_en_")
        en_edit_unchange_caption_key = edit_unchange_caption_key.replace("diff_", "diff_en_")
        if en_edit_caption_key in caption_dict and en_edit_unchange_caption_key in caption_dict:
            if rng.random() > 0.5:
                edit_caption_key = en_edit_caption_key
                edit_unchange_caption_key = en_edit_unchange_caption_key
                input_caption_key = input_caption_key.replace("diff_", "diff_en_")
                output_caption_key = output_caption_key.replace("diff_", "diff_en_")

        edit_caption = rng.choice(
            [caption_dict[edit_caption_key]["user_des"]]
            + [caption_dict[k] for k in GENERAL_DIFF_BOT_KEYS["others"] if k in caption_dict]
        )

        # parsing image caption
        image_captions = []
        for item_index, it in enumerate(item["interleave_array"]):
            if it.startswith("tos://"):
                image_uid = it.split("/")[-1].split("_")[-1]
                if (
                    image_uid not in image_meta_dict
                    or "caption_dict" not in image_meta_dict[image_uid]
                    or image_meta_dict[image_uid]["caption_dict"] is None
                ):
                    caption_dict_ = {}
                else:
                    caption_dict_ = json.loads(image_meta_dict[image_uid]["caption_dict"])
                if item_index == len(item["interleave_array"]) - 1:
                    # output image
                    # image_captions.append(caption_dict_[output_caption_key])
                    image_captions.append(
                        BaseFormatter.maybe_interleave_image_caption(
                            caption_dict=caption_dict,
                            edit_caption_key=edit_caption_key,
                            image_uid=image_uid,
                            image_meta_caption=caption_dict_.get(output_caption_key, None),
                            interleave_uid=item["uid"],
                        )
                    )
                else:
                    # image_captions.append(caption_dict_[input_caption_key])
                    image_captions.append(
                        BaseFormatter.maybe_interleave_image_caption(
                            caption_dict=caption_dict,
                            edit_caption_key=edit_caption_key,
                            image_uid=image_uid,
                            image_meta_caption=caption_dict_.get(input_caption_key, None),
                            interleave_uid=item["uid"],
                        )
                    )

        assert len(image_captions) == 2, "please check image meta data"
        return image_captions[0], edit_caption, image_captions[1]

    def parse_task_tag(self, tag_prior, misc_info_map, caption_dict):
        if tag_prior is not None:
            local_global_task = tag_prior
        else:
            local_global_task = misc_info_map.get(
                "human_selected_dict_edit_function", "unknown"
            )
            for task in ["全局编辑", "局部编辑", "unknown"]:
                if task in local_global_task:
                    local_global_task = task
                    break
            if local_global_task not in ["全局编辑", "局部编辑", "unknown"]:
                local_global_task = "unknown"
        return local_global_task

    def parse_edit_tags(self, local_global_task, caption_dict, misc_info_map, item):
        edit_tags = []
        local_global_tag_map = {
            "unknown": [0, 0],
            "局部编辑": [0, 1],
            "全局编辑": [1, 0]
        }
        edit_tags += local_global_tag_map.get(local_global_task, [0, 0])
        id_preserve = False
        if "task_v1_dict" in caption_dict:
            task = json.dumps(
                caption_dict["task_v1_dict"], ensure_ascii=False
            )
            if "ID保持" in task:
                id_preserve = True
        elif "task_dict" in caption_dict:
            task_list = caption_dict["task_dict"]["task_list"]
            if "ID保持" in task_list:
                id_preserve = True
        elif item.get("score_map", None):
            if item["score_map"].get("clip_guie_object_score", 0) > 1.5:
                id_preserve = True
        else:
            pass

        if id_preserve:
            edit_tags += [0, 1]
        else:
            edit_tags += [1, 0]
        return edit_tags, id_preserve

    def general_edit(self, data_dict, rng):

        if "input_image_bytes" not in data_dict and "none0" not in data_dict:
            interleave_meta_list = data_dict["interleave_meta_list"]

            first_node = json.loads(interleave_meta_list[0])
            if self.is_non_training_root_node(first_node, len(interleave_meta_list)):
                interleave_meta_list = interleave_meta_list[1:]
                logger.debug(f"Skip first root node {first_node['data_source_array']}")

            # item = json.loads(rng.choice(interleave_meta_list))
            item = json.loads(interleave_meta_list[0])
            custom_tags = item["custom_tags"]
            image_mapping = pickle.loads(data_dict.pop("image_raw_map_pkl"))
            caption_dict = json.loads(item["caption_dict"])
            image_meta_dict = json.loads(data_dict["image_meta_dict"])
            misc_info_map = item["misc_info_map"]
            tmp_o = self.tmp_o
            item_data_source = item["data_source_array"]

            local_global_task = self.parse_task_tag(self.tag_prior, misc_info_map, caption_dict)
            ieo_caption = self.get_caption(rng, local_global_task, caption_dict, item, image_meta_dict)

            # get image binary
            images, urls = BaseFormatter.get_image_binary(image_mapping, item["interleave_array"])
            assert len(images) == 2, "please check num of images"

            items = [images[0], ieo_caption[0], ieo_caption[1], ieo_caption[2], images[1]]

            # drop text
            items, edit_caption, output_caption_ori = self.drop_io_edit_text(rng, items)
            # drop image cond
            prob = rng.random()
            image_cond_mask = prob >= self.edit_image_cond_dropout

            # edit tags
            edit_tags, id_preserve = self.parse_edit_tags(
                local_global_task, caption_dict, misc_info_map, item
            )

            edit_tags = [edit_tags, tmp_o]
        elif "input_image_bytes" in data_dict: # multi-reference wearable object insertion
            image_ori_bytes = data_dict["input_image_bytes"]
            image_ref_bytes = data_dict["ref_image_bytes"]
            image_bytes = data_dict["tar_image_bytes"]

            caption_lst = [data_dict["input_pe_prompt"], data_dict["ref_pe_prompt"], data_dict["tar_pe_prompt"]]

            items = [image_ori_bytes, image_ref_bytes, image_bytes, caption_lst]
            image_cond_mask = None
            edit_tags = [[0, 1, 1, 0]]
            id_preserve = False

            edit_caption = data_dict["edit_caption"]

            output_caption_ori = data_dict["tar_pe_prompt"] # target image caption
            custom_tags = ["accessory"] 
        else: # referring expression segmentation 
            if "none9" in data_dict:
                image_ori_bytes = data_dict["none1"] # source image
                image_bytes = data_dict["none0"] # target image
                ori_mask_bytes = data_dict["none2"] # GT referring expression segmentation mask
                caption_lst = [data_dict["none3"], data_dict["none4"], data_dict["none5"], data_dict["none6"], data_dict["none7"], data_dict["none8"], data_dict["none9"]]
                edit_dis = data_dict["none7"] # referring expression
                color_name_zh = data_dict["none8"]
                color_name_en = data_dict["none9"]
                edit_caption_lst = [f"将图中 {edit_dis}涂成{color_name_zh}。", 
                                    f"将图中 {edit_dis}以mask形式涂抹成{color_name_zh}以实现分割效果。", 
                                    f"Paint {edit_dis} in the image with {color_name_en} color.",
                                    f"Apply {color_name_en} color to {edit_dis} in the form of a mask to achieve the segmentation effect."]
                edit_caption = random.choice(edit_caption_lst)
                output_caption_ori = caption_lst[2] # target caption
            else: # referring expression object removal
                image_ori_bytes = data_dict["none0"] # source image
                image_bytes = data_dict["none1"] # target image
                ori_mask_bytes = data_dict["none3"] # GT referring expression segmentation mask
                caption_lst = [data_dict["none4"], data_dict["none5"], data_dict["none6"], data_dict["none7"]]
                edit_dis = data_dict["none7"] # referring expression
                edit_caption_lst = [f"移除 {edit_dis}。",
                        f"删除 {edit_dis}。",
                        f"去除 {edit_dis}。",
                        f"消除 {edit_dis}。",
                        f"删掉 {edit_dis}。",
                        f"删去 {edit_dis}。",
                        f"Remove {edit_dis}.",
                        f"Delete {edit_dis}.",
                        ]
                edit_caption = random.choice(edit_caption_lst)
                output_caption_ori = caption_lst[1] # target caption
            items = [image_ori_bytes, image_bytes, ori_mask_bytes, caption_lst]
            image_cond_mask = None
            edit_tags = [[0, 1, 1, 0]]
            id_preserve = False
            custom_tags = ["refcoco"]

        return items, image_cond_mask, edit_tags, id_preserve, edit_caption, output_caption_ori, custom_tags


class SingleRef_Task_Formatter(SingleRefFormatter):
    def get_caption(self, rng, local_global_task, caption_dict, item, image_meta_dict):
        valid_bot_type = self.caption_version

        input_caption_ind = -1
        output_caption_ind = -1
        edit_caption_ind = -1
        valid_indices = [
            i
            for i, k in enumerate(SINGLE_TASK_BOT_KEYS[valid_bot_type][0])
            if k in caption_dict
        ]
        if self.io_caption_mode == "random":
            input_caption_ind = rng.choice([0, 1])
            output_caption_ind = rng.choice([0, 1])
            edit_caption_ind = rng.choice([0, 1])
        elif self.io_caption_mode == "output_general":
            input_caption_ind = rng.choice([0, 1])
            output_caption_ind = 0
            edit_caption_ind = rng.choice([0, 1])
        elif self.io_caption_mode == "random_pair":
            input_caption_ind = rng.choice([0, 1])
            output_caption_ind = input_caption_ind
            edit_caption_ind = input_caption_ind
        else:
            raise NotImplementedError

        valid_caption_keys = [SINGLE_TASK_BOT_KEYS[valid_bot_type][0][i] for i in valid_indices]
        valid_detailed_caption_keys = [k for k in valid_caption_keys if "detailed" in k]
        if len(valid_detailed_caption_keys) > 0:
            detailed_ind = SINGLE_TASK_BOT_KEYS[valid_bot_type][0].index(
                valid_detailed_caption_keys[0]
            )
            detailed_edit_caption = caption_dict[
                SINGLE_TASK_BOT_KEYS[valid_bot_type][0][detailed_ind]
            ]["user_des"]
            if re.search(r'["\'“”]', detailed_edit_caption):
                input_caption_ind = detailed_ind
                output_caption_ind = input_caption_ind
                edit_caption_ind = output_caption_ind

        input_caption_key = SINGLE_TASK_BOT_KEYS[valid_bot_type][1][input_caption_ind]
        output_caption_key = SINGLE_TASK_BOT_KEYS[valid_bot_type][1][output_caption_ind]
        edit_caption_key = SINGLE_TASK_BOT_KEYS[valid_bot_type][0][edit_caption_ind]
        edit_unchange_caption_key = (
            SINGLE_TASK_BOT_KEYS[valid_bot_type][2]
            if len(SINGLE_TASK_BOT_KEYS[valid_bot_type]) > 2
            else None
        )
        if edit_caption_key not in caption_dict:
            raise ValueError(
                # f"invalid data: {item['uid']} task={local_global_task} from {item['data_source_array']}. \n"
                # f"edit_caption_key {edit_caption_key} not in {caption_dict.keys()}"
                f""
            )

        en_edit_caption_key = edit_caption_key.replace("diff_", "diff_en_")
        en_edit_unchange_caption_key = edit_unchange_caption_key.replace("diff_", "diff_en_") if edit_unchange_caption_key is not None else None
        if en_edit_caption_key in caption_dict and (en_edit_unchange_caption_key is None or en_edit_unchange_caption_key in caption_dict):
            if rng.random() > 0.5:
                edit_caption_key = en_edit_caption_key
                edit_unchange_caption_key = en_edit_unchange_caption_key
                input_caption_key = input_caption_key.replace("diff_", "diff_en_")
                output_caption_key = output_caption_key.replace("diff_", "diff_en_")

        edit_caption = caption_dict[edit_caption_key]["user_des"]

        # parsing image caption
        image_captions = []
        for item_index, it in enumerate(item["interleave_array"]):
            if it.startswith("tos://"):
                image_uid = it.split("/")[-1].split("_")[-1]
                if (
                    image_uid not in image_meta_dict
                    or "caption_dict" not in image_meta_dict[image_uid]
                    or image_meta_dict[image_uid]["caption_dict"] is None
                ):
                    caption_dict_ = {}
                else:
                    caption_dict_ = json.loads(image_meta_dict[image_uid]["caption_dict"])

                if item_index == len(item["interleave_array"]) - 1:
                    # output image
                    # image_captions.append(caption_dict_[output_caption_key])
                    image_captions.append(
                        BaseFormatter.maybe_interleave_image_caption(
                            caption_dict=caption_dict,
                            edit_caption_key=edit_caption_key,
                            image_uid=image_uid,
                            image_meta_caption=caption_dict_.get(output_caption_key, None),
                            interleave_uid=item["uid"],
                        )
                    )
                else:
                    # image_captions.append(caption_dict_[input_caption_key])
                    image_captions.append(
                        BaseFormatter.maybe_interleave_image_caption(
                            caption_dict=caption_dict,
                            edit_caption_key=edit_caption_key,
                            image_uid=image_uid,
                            image_meta_caption=caption_dict_.get(input_caption_key, None),
                            interleave_uid=item["uid"],
                        )
                    )
        assert len(image_captions) == 2, "please check image meta data"
        return image_captions[0], edit_caption, image_captions[1]