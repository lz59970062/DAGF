import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import requests

from typing import Union, List, Optional
import numpy as np 
 

def _default_dinov3_repo() -> str:
    """Resolve the local DINOv3 repository used by torch.hub."""
    env_path = os.getenv("DAGF_DINOV3_REPO")
    if env_path:
        return env_path
    package_root = Path(__file__).resolve().parents[3]
    candidates = [package_root / "dinov3", package_root.parent / "dinov3"]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return "dinov3"


class Dinov3Wrapper(nn.Module): 
    MODEL_DINOV3_VITS = "dinov3_vits16"
    MODEL_DINOV3_VITSP = "dinov3_vits16plus"
    MODEL_DINOV3_VITB = "dinov3_vitb16"
    MODEL_DINOV3_VITL = "dinov3_vitl16"
    MODEL_DINOV3_VITHP = "dinov3_vith16plus"
    MODEL_DINOV3_VIT7B = "dinov3_vit7b16"
    MODEL_TO_NUM_LAYERS = {
        MODEL_DINOV3_VITS: 12,
        MODEL_DINOV3_VITSP: 12,
        MODEL_DINOV3_VITB: 12,
        MODEL_DINOV3_VITL: 24,
        MODEL_DINOV3_VITHP: 32,
        MODEL_DINOV3_VIT7B: 40,
    }
    def __init__(self, config: str = "dinov3_vitl16", device: str = "auto", visual_only: bool = True,feature_map: bool = True, preserve_resolution: bool = True,clipmode = False, pretrained: bool = True):
        """
        初始化Dinov3模型
        """ 
        super().__init__()
        self.config = config
        self.device = device
        self.visual_only = visual_only
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        self.feature_map = feature_map 
        self.preserve_resolution = preserve_resolution
        self.clipmode = clipmode 
        self.pretrained = pretrained
        
        if not clipmode:
            self._load_model()
        else : 
            self._load_model_vision_test() 
            self.visual_only = False 
            
    def _load_model(self):
        """加载Dinov3模型"""
        MODEL_DINOV3_VITL = self.config 
        MODEL_NAME = MODEL_DINOV3_VITL
        DINOV3_GITHUB_LOCATION = _default_dinov3_repo()
        weights = "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth" if self.pretrained else None
        self.model = torch.hub.load(
        repo_or_dir=DINOV3_GITHUB_LOCATION,
            model=MODEL_NAME,
            source="local" ,
            weights=weights,
            pretrained=self.pretrained
        )
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu" 
        self.model.to(self.device)
        # 保留原有固定尺寸预处理（用于兼容），但默认走保留分辨率路径 
        # self.blocks = self.model.blocks
        self.patch_size = self.model.patch_size if hasattr(self.model, 'patch_size') else 16
        self.n_layers = self.MODEL_TO_NUM_LAYERS.get(MODEL_NAME)
        
    def _load_model_vision_test(self):
        import sys
        import math
        from enum import Enum
        
        DINOV3_GITHUB_LOCATION = _default_dinov3_repo()
        
        # dinov3_vitl16_dinotxt_tet1280d20h24l, tokenizer = torch.hub.load(DINOV3_GITHUB_LOCATION, 'dinov3_vitl16_dinotxt_tet1280d20h24l', 
        #                                                                  weights=, 
        #                                                                  backbone_weights=
        #                                                                  <BACKBONE/CHECKPOINT/URL/OR/PATH>)
        if DINOV3_GITHUB_LOCATION not in sys.path:
            sys.path.append(DINOV3_GITHUB_LOCATION)
            
        from dinov3.eval.text.dinotxt_model import DINOTxt, DINOTxtConfig
        from dinov3.eval.text.text_transformer import TextTransformer
        from dinov3.eval.text.tokenizer import get_tokenizer
        from dinov3.hub.backbones import dinov3_vitl16, Weights as BackboneWeights, convert_path_or_url_to_url
        from dinov3.hub.utils import DINOV3_BASE_URL
        
        class DINOTxtWeights(Enum):
            LVTD2300M = "LVTD2300M"
            
        pretrained = True
        weights = DINOTxtWeights.LVTD2300M
        backbone_weights = BackboneWeights.LVD1689M
        bpe_path_or_url = "https://dl.fbaipublicfiles.com/dinov3/thirdparty/bpe_simple_vocab_16e6.txt.gz"
        check_hash = False

        dinotxt_config = DINOTxtConfig(
            embed_dim=2048,
            vision_model_freeze_backbone=True,
            vision_model_train_img_size=224,
            vision_model_use_class_token=True,
            vision_model_use_patch_tokens=True,
            vision_model_num_head_blocks=2,
            vision_model_head_blocks_drop_path=0.3,
            vision_model_use_linear_projection=False,
            vision_model_patch_tokens_pooler_type="mean",
            vision_model_patch_token_layer=1,
            text_model_freeze_backbone=False,
            text_model_num_head_blocks=0,
            text_model_head_blocks_is_causal=False,
            text_model_head_blocks_drop_prob=0.0,
            text_model_tokens_pooler_type="argmax",
            text_model_use_linear_projection=True,
            init_logit_scale=math.log(1 / 0.07),
            init_logit_bias=None,
            freeze_logit_scale=False,
        )
        
        vision_backbone = dinov3_vitl16(pretrained=pretrained, weights=backbone_weights)
        text_backbone = TextTransformer(
            context_length=77,
            vocab_size=49408,
            dim=1280,
            num_heads=20,
            num_layers=24,
            ffn_ratio=4,
            is_causal=True,
            ls_init_value=None,
            dropout_prob=0.0,
        )
        
        model = DINOTxt(model_config=dinotxt_config, vision_backbone=vision_backbone, text_backbone=text_backbone)
        
        if pretrained:
            model.visual_model.backbone = vision_backbone
            model.eval()
            if weights == DINOTxtWeights.LVTD2300M:
                url = f"{DINOV3_BASE_URL}/dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth"
            else:
                raise AssertionError(f"Unsuported weights for DINOTxt: {weights}")
             
            url = convert_path_or_url_to_url(url)
            vision_head_and_text_encoder_state_dict = torch.hub.load_state_dict_from_url(url, check_hash=check_hash)
            model.load_state_dict(vision_head_and_text_encoder_state_dict, strict=False)
        else:
            model.init_weights()
            
        self.model = model
        self.tokenizer = get_tokenizer(bpe_path_or_url=bpe_path_or_url)
        
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.patch_size = self.model.visual_model.backbone.patch_size 
        self.n_layers = self.model.visual_model.backbone.n_blocks 
        
        
    def _preprocess_image(self, image: Union[str, Image.Image, np.ndarray]) -> Image.Image:
        """
        统一图像预处理，将各种输入格式转换为PIL图像
        
        Args:
            image: 图像路径、PIL图像或numpy数组
            
        Returns:
            Image.Image: 预处理后的PIL图像
        """
        if isinstance(image, str):
            if image.startswith(('http://', 'https://')):
                image = Image.open(requests.get(image, stream=True).raw)
            else:
                image = Image.open(image)
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        return image
    
    def _preprocess_keep_resolution(self, image: Image.Image) -> torch.Tensor:
        """不改变分辨率的预处理：RGB→张量→归一化→补边到patch整除"""
        if image.mode != "RGB":
            image = image.convert("RGB")
        np_img = np.array(image).astype(np.float32) / 255.0  # H W C, [0,1]
        tensor = torch.from_numpy(np_img).permute(2, 0, 1)  # C H W
        # CLIP 常用归一化统计
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
        tensor = (tensor - mean) / std
        # 补齐到patch整除
        _, h, w = tensor.shape
        ph = self.patch_size if hasattr(self, 'patch_size') else getattr(self.model, 'patch_size', 14)
        pad_h = (ph - (h % ph)) % ph
        pad_w = (ph - (w % ph)) % ph
        if pad_h != 0 or pad_w != 0:
            # pad: (left, right, top, bottom)
            tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode='replicate')
        tensor = tensor.unsqueeze(0).to(self.device)
        return tensor
    
    def _preprocess_for_model(self, image: Image.Image) -> torch.Tensor:
        """
        PE-Core CLIP图像预处理
        
        Args:
            image: PIL图像
            
        Returns:
            torch.Tensor: 预处理后的张量
        """
        if self.preserve_resolution:
            return self._preprocess_keep_resolution(image)
        else:
            processed_image = self.preprocess(image).unsqueeze(0).to(self.device)
            return processed_image
    
    def forward(self, image: Union[str, Image.Image, np.ndarray, torch.Tensor]) -> torch.Tensor:
        """
        前向传播，编码图像返回特征向量
        
        Args:
            image: 图像路径、PIL图像、numpy数组或预处理后的张量
            
        Returns:
            torch.Tensor: 图像特征向量
        """
        if self.feature_map:
            return self.get_feature_map(image)
        else:
            return self.encode_image(image)
    
    def encode_image(self, image: Union[str, Image.Image, np.ndarray, torch.Tensor], norm: bool = True) -> torch.Tensor:
        """
        编码图像，返回特征向量
        
        Args:
            image: 图像路径、PIL图像、numpy数组或预处理后的张量
            norm: 是否进行L2归一化
            
        Returns:
            torch.Tensor: 图像特征向量
        """
        raise NotImplementedError("Dinov3Wrapper暂不支持encode_image方法")

    def get_feature_map(self, image: Union[str, Image.Image, np.ndarray, torch.Tensor], 
                       layer_idx: Optional[int] = None) -> torch.Tensor:
        """
        获取BCHW格式的特征图
        
        Args:
            image: 图像路径、PIL图像、numpy数组或预处理后的张量
            layer_idx: 指定层索引，None表示最后一层
            
        Returns:
            torch.Tensor: BCHW格式的特征图 [batch, channels, height, width]
        """
        # 如果已经是预处理后的张量，直接使用
        if isinstance(image, torch.Tensor):
            inputs = image.to(self.device)
        else:
            # 统一图像预处理
            pil_image = self._preprocess_image(image)
            inputs = self._preprocess_for_model(pil_image)
 
            
        return self._get_feature_map_from_tensor(inputs, layer_idx)
    
    def _get_feature_map_from_tensor(self, tensor_input: torch.Tensor, 
                                    layer_idx: Optional[int] = None) -> torch.Tensor:
        """从张量输入获取PE-Core CLIP特征图"""
        # 确保输入在正确的设备上
        if tensor_input.device != self.device:
            tensor_input = tensor_input.to(self.device)
        layers = self.n_layers if layer_idx is None else [layer_idx] 
        if self.clipmode:
            feats = self.model.visual_model.backbone.get_intermediate_layers(tensor_input, n=layers, reshape=True, norm=True)
        else:
            feats = self.model.get_intermediate_layers(tensor_input, n=layers, reshape=True, norm=True)

        return feats[-1]
    def get_intermediate_layers(self, image: Union[str, Image.Image, np.ndarray, torch.Tensor], layer_idx: List[int]):
        if self.clipmode:
            return list(self.model.visual_model.backbone.get_intermediate_layers(image, n=layer_idx ,reshape=False,norm=True))
        else:
            return list(self.model.get_intermediate_layers(image, n=layer_idx ,reshape=False,norm=True)) 

    def encode_text(self, text: Union[str, List[str]]) -> torch.Tensor:
        """
        编码文本（仅在非visual_only模式下支持）
        
        Args:
            text: 文本或文本列表
            
        Returns:
            torch.Tensor: 文本特征向量
        """
        if not self.clipmode:
            raise NotImplementedError("Dinov3Wrapper暂不支持encode_text方法")
        else:
            if isinstance(text, str):
                text = [text]
            text_tokens = self.tokenizer.tokenize(text).to(self.device)
            text_features = self.model.encode_text(text_tokens, normalize=True)
            return text_features
        
    def compute_similarity(self, image: Union[str, Image.Image, np.ndarray, torch.Tensor], 
                          text: Union[str, List[str]]) -> torch.Tensor:
        """
        计算图像和文本的相似度（仅在非visual_only模式下支持）
        
        Args:
            image: 图像
            text: 文本或文本列表
            
        Returns:
            torch.Tensor: 相似度分数
        """
        if not self.clipmode:
            raise NotImplementedError("Dinov3Wrapper暂不支持compute_similarity方法")
        else:
            image_tensor = self._preprocess_for_model(image) 
            if isinstance(text, str):
                text = [text]
            text_tokens = self.tokenizer.tokenize(text).to(self.device)
            logics,_  =self.model.get_logits(image_tensor, text_tokens)
              
            return logics 
    def get_atten_map(self,image , text: Union[str, List[str]]):
        if not self.clipmode:
            raise NotImplementedError("Dinov3Wrapper暂不支持get_atten_map方法")
        else:
            if isinstance(text, str):
                text = [text]
            if isinstance(image, torch.Tensor):
                image_tensor = image.to(self.device)
            if isinstance(image, (str, Image.Image )): 
                image_tensor = self._preprocess_for_model(image)
            h,w = image_tensor.shape[2]//self.patch_size , image_tensor.shape[3]//self.patch_size  
            text_tokens = self.tokenizer.tokenize(text).to(self.device)
            text_features = self.model.encode_text(text_tokens, normalize=True)    
            class_token, patch_tokens, backbone_patch_tokens = self.model.visual_model.get_class_and_patch_tokens(image_tensor) 
            b,l,c = patch_tokens.shape 
            class_token = class_token.unsqueeze(1).expand(-1,l,-1)
            combined_tokens = torch.cat([class_token, patch_tokens], dim=-1)  #
            # combined_tokens = torch.cat([patch_tokens, class_token], dim=-1)  # 
            attention_map = text_features @ combined_tokens.permute(0,2,1)  
            b_txt = text_features.shape[0] 
            attention_map = attention_map.reshape(b_txt*b, h, w) 
            return attention_map 
        
    def get_feature_dim(self):
        if not self.clipmode:
            return self.model.embed_dim 
        else:
            return self.model.visual_model.backbone.num_features 

    def get_patch_size(self):
        return self.patch_size   
    
    def train(self, mode: bool = True):
        """设置训练模式"""
        super().train(mode)
        if self.model is not None:
            self.model.train(mode)
        return self
    
    def eval(self):
        """设置评估模式"""
        super().eval()
        if self.model is not None:
            self.model.eval()
        return self
    
    

 
