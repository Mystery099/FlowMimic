import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer
import warnings
import os
import huggingface_hub
from hpsv2.utils import root_path, hps_version_map
from typing import Union
import torch.backends.cudnn as cudnn
import logging

from timm.models import create_model
from projects.unicorn.common import aes_models
from projects.unicorn.common.data_preprocess import build_transform2
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from common.fs import download
warnings.filterwarnings("ignore", category=UserWarning)
Image.MAX_IMAGE_PIXELS = None


IMAGENET_DEFAULT_MEAN = [0.48145466, 0.4578275, 0.40821073]
IMAGENET_DEFAULT_STD = [0.26862954, 0.26130258, 0.27577711]

transform = build_transform2(336, is_train=False)

def preprocess(img):
    output = {}
    factor = 1.0
    output['factor']=factor
    img = transform(img)
    output['body']=img
    return output

class MovieAesScorer():
    def __init__(self, cuda_id=0, graph="<redacted-aes-checkpoint-path>"):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        # fix the seed for reproducibility
        torch.manual_seed(0)
        np.random.seed(0)

        cudnn.benchmark = True

        self.model = create_model(
            'CLIP_L14_336',
            pretrained=False,
            num_classes=0,
            drop_rate=0,
            drop_path_rate=0.1,
            attn_drop_rate=0,
            drop_block_rate=None,
            use_mean_pooling=True,
            init_scale=0.001,
            use_rel_pos_bias=True,
            use_abs_pos_emb=True,
            init_values=0
        )
        self.model.head = nn.Sequential(
                nn.Linear(in_features=1024, out_features=512, bias=False),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(in_features=512, out_features=3, bias=False),
                nn.Softmax())

        #load model weight
        checkpoint_model = torch.load(download(graph), map_location='cpu')
        #for k in checkpoint_model:print(k)
        self.model.load_state_dict(checkpoint_model['model_ema'])
        self.model.to(self.device)
        self.model.eval()

    def predict(self, img, item=None):
        try:
            item['body']=img
            item=preprocess(item)
            ort_outs = self.get_score(item['body'].unsqueeze(0))
            output = ort_outs.squeeze(1).cpu().detach().numpy()
            score = 1.0 * output[0][0] + 2.0 * output[0][1] + 3.0 * output[0][2]
            return {
                "movie_aes_score_float": score,
            }
        except Exception as e:
            logging.error(f"{e}; uid:{item.get('uid')}")
            return None

    def get_score(self, img):
        img = img.to(self.device, non_blocking=True)
        with torch.cuda.amp.autocast():
            ort_outs = self.model(img)

        return ort_outs

    def score(self, items=[]):
        res=[]
        imgs = []
        factors = []
        for item in items:
            imgs.append(item['body'])
            factors.append(item['factor'])
        imgs=torch.stack(imgs,dim=0)
        ort_outs_score = self.get_score(imgs)
        for i in range(ort_outs_score.shape[0]):
            output = ort_outs_score.squeeze(1).cpu().detach().numpy()
            score = 1.0 * output[i][0] + 2.0 * output[i][1] + 3.0 * output[i][2]
            res.append(score)
        return res
    
class HPSScorer:
    def __init__(self, cp: str = None, hps_version: str = "v2.1"):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.model, _, self.preprocess_val = create_model_and_transforms(
            'ViT-H-14',
            'laion2B-s32B-b79K',
            precision='amp',
            device=self.device,
            jit=False,
            force_quick_gelu=False,
            force_custom_text=False,
            force_patch_dropout=False,
            force_image_size=None,
            pretrained_image=False,
            image_mean=None,
            image_std=None,
            light_augmentation=True,
            aug_cfg={},
            output_dict=True,
            with_score_predictor=False,
            with_region_predictor=False
        )
        
        if not os.path.exists(root_path):
            os.makedirs(root_path)
        if cp is None:
            cp = huggingface_hub.hf_hub_download("xswu/HPSv2", hps_version_map[hps_version])
        
        checkpoint = torch.load(cp, map_location=self.device)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.tokenizer = get_tokenizer('ViT-H-14')
        self.model = self.model.to(self.device).eval()
    def score(self, img_path: Union[list, str, Image.Image], prompt: str, cp: str = None) -> list:
        if isinstance(img_path, list):
            result = []
            for one_img_path in img_path:
                # Load your image and prompt
                with torch.no_grad():
                    # Process the image
                    if isinstance(one_img_path, str):
                        image = self.preprocess_val(Image.open(one_img_path)).unsqueeze(0).to(device=self.device, non_blocking=True)
                    elif isinstance(one_img_path, Image.Image):
                        image = self.preprocess_val(one_img_path).unsqueeze(0).to(device=self.device, non_blocking=True)
                    else:
                        raise TypeError('The type of parameter img_path is illegal.')
                    # Process the prompt
                    text = self.tokenizer([prompt]).to(device=self.device, non_blocking=True)
                    # Calculate the HPS
                    with torch.cuda.amp.autocast():
                        outputs = self.model(image, text)
                        image_features, text_features = outputs["image_features"], outputs["text_features"]
                        logits_per_image = image_features @ text_features.T

                        hps_score = torch.diagonal(logits_per_image).cpu().numpy()
                result.append(hps_score[0])    
            return result
        elif isinstance(img_path, str):
            # Load your image and prompt
            with torch.no_grad():
                # Process the image
                image = self.preprocess_val(Image.open(img_path)).unsqueeze(0).to(device=self.device, non_blocking=True)
                # Process the prompt
                text = self.tokenizer([prompt]).to(device=self.device, non_blocking=True)
                # Calculate the HPS
                with torch.cuda.amp.autocast():
                    outputs = self.model(image, text)
                    image_features, text_features = outputs["image_features"], outputs["text_features"]
                    logits_per_image = image_features @ text_features.T

                    hps_score = torch.diagonal(logits_per_image).cpu().numpy()
            return [hps_score[0]]
        elif isinstance(img_path, Image.Image):
            # Load your image and prompt
            with torch.no_grad():
                # Process the image
                image = self.preprocess_val(img_path).unsqueeze(0).to(device=self.device, non_blocking=True)
                # Process the prompt
                text = self.tokenizer([prompt]).to(device=self.device, non_blocking=True)
                # Calculate the HPS
                with torch.cuda.amp.autocast():
                    outputs = self.model(image, text)
                    image_features, text_features = outputs["image_features"], outputs["text_features"]
                    logits_per_image = image_features @ text_features.T

                    hps_score = torch.diagonal(logits_per_image).cpu().numpy()
            return [hps_score[0]]
        else:
            raise TypeError('The type of parameter img_path is illegal.')

class DistributionAlignmentLoss(nn.Module):
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, scores_list):
        if not isinstance(scores_list, torch.Tensor):
            scores_list = torch.tensor(scores_list, dtype=torch.float32)

        pred_scores = scores_list[:, 0]  
        gt_scores = scores_list[:, 1]   

        pred_probs = F.softmax(pred_scores / self.temperature, dim=0)
        gt_probs = F.softmax(gt_scores / self.temperature, dim=0)

        loss = F.kl_div(
            torch.log(pred_probs),  
            gt_probs.detach(),      
            reduction='batchmean'   
        )
        return loss

class AbsoluteScoreLoss(nn.Module):
    def __init__(self, mode='l1'):
        super().__init__()
        self.mode = mode

    def forward(self, scores_list):
        scores = torch.as_tensor(scores_list, dtype=torch.float32)
        pred, gt = scores[:, 0], scores[:, 1]
        
        if self.mode == 'l1':
            return torch.abs(pred - gt).mean()  
        elif self.mode == 'l2':
            return ((pred - gt) ** 2).mean()   
        else:
            raise ValueError("Invalid mode. Choose 'l1' or 'l2'.")

def tensor_to_pil(tensor):
    return Image.fromarray(
        np.transpose(
            ((tensor.detach().cpu().float().numpy() + 1) * 127.5)
            .clip(0, 255)
            .astype(np.uint8),
            (1, 2, 0)
        )
    )

def elementwise_mse(list_a, list_b):
    losses = []
    for a, b in zip(list_a, list_b):
        assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"
        losses.append(F.mse_loss(input=a, target=b, reduction="none").mean())
        
    return torch.sum(torch.stack(losses)) if losses else torch.tensor(0.0)

def inverse_gaussian_weight(t):
    gauss = torch.exp(-(t - 600)**2 / (2 * 150**2))
    weights = 1.0 + 0.66 * (1 - gauss)  
    
    return weights
