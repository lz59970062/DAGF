import os
import sys
from typing import List, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

try:
    from .backbones import Dinov3Wrapper
    from .dpt import DPTHead
except Exception:
    _CUR_DIR = os.path.dirname(os.path.abspath(__file__))
    if _CUR_DIR not in sys.path:
        sys.path.insert(0, _CUR_DIR)
    from backbones import Dinov3Wrapper
    from dpt import DPTHead
import torch.nn.functional as F  

class Attention(nn.Module):
    def __init__(self,dim,num_heads,qkv_bias=False,qk_scale=None,attn_drop=0.,proj_drop=0.):
        super(Attention,self).__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv=nn.Linear(dim,dim*3,bias=qkv_bias)
        self.attn_drop=nn.Dropout(attn_drop)
        self.proj=nn.Linear(dim,dim)
        self.proj_drop=nn.Dropout(proj_drop)
        
    def forward(self,x):
        B,N,C=x.shape
        qkv=self.qkv(x).reshape(B,N,3,self.num_heads,-1).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        attn=q@k.transpose(-2,-1)*self.scale
        attn=attn.softmax(dim=-1)
        attn=self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class RandomWeightedPool2d(nn.Module):
    """期望=平均池化，方差可控的随机加权池化"""
    def __init__(self, sigma=1.0, trainable=False):
        super().__init__()
        self.sigma = sigma
        self.trainable = trainable

    def forward(self, x):
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        device = x.device
        dtype = x.dtype

        if self.training:                       # 训练阶段：随机权重
            # 采样 log-normal 权重，保证正且和=1
            w = torch.randn(B, 1, H, W, device=device, dtype=dtype) * self.sigma
            w = w.exp()                         # >0
            w = w / w.sum(dim=[2, 3], keepdim=True)  # 归一化
        else:                                   # 推理阶段：期望=平均池化
            w = torch.full((B, 1, H, W), 1.0/(H*W), device=device, dtype=dtype)

        # 加权求和 => [B, C, 1, 1]
        x = (x * w).sum(dim=[2, 3], keepdim=True)
        return x

class simple_score_head(nn.Module):
    def __init__(self, dim):
        super(simple_score_head, self).__init__()
        
        self.pool = RandomWeightedPool2d() 
        
        self.fc = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim *2, 1)
        )

    def forward(self, x,return_additional_features=False):
        # x: [B, C, H, W]
        
        x = self.pool(x)      # [B, C, 1, 1]
        x = x.view(x.size(0), -1)  # [B, C]
        if return_additional_features:
            add_feat = x.clone()
        x = self.fc(x)
        
        if return_additional_features:
            return x, {"feature_vec": add_feat}
        
        return x

class score_head(nn.Module):
    def __init__(
        self,
        dim,
        sigma=1.0,
        use_attention: bool = False,
        dropout: float = 0.0,
        worst_k_ratio: float = 0.1,
        worst_k_mix_lambda: float = 0.5,
        use_worstk_with_attention: bool = False,
        attention_mix_lambda: float = 0.5,
        use_random_pool: bool = True,
        use_multi_channel_attention: bool = False,
    ):
        super(score_head, self).__init__()
        self.use_attention = use_attention
        self.worst_k_ratio = worst_k_ratio # 控制只看最差的百分之几
        self.mix_lambda = float(worst_k_mix_lambda)  # global/worst-k 混合系数
        self.use_worstk_with_attention = bool(use_worstk_with_attention)
        self.attention_mix_lambda = float(attention_mix_lambda)
        self.use_random_pool = bool(use_random_pool)
        self.use_multi_channel_attention = bool(use_multi_channel_attention)
        
        if self.use_attention:
            # 改进：引入空间注意力 (Spatial Attention)
            # 轻量级注意力网络
            # 根据 use_multi_channel_attention 决定输出通道数
            out_channels = dim if self.use_multi_channel_attention else 1
            self.attention_net = nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim), # 深度卷积捕获局部上下文
                nn.GELU(),
                nn.Conv2d(dim, out_channels, kernel_size=1), # 映射到空间logits
            )
            # 可学习温度，控制空间竞争的尖锐程度
            self.attn_temp = nn.Parameter(torch.ones(1))
        
        # 默认使用随机加权池化，有助于改进特征图空间特性
        # 训练时随机权重提供正则化，推理时退化为平均池化（期望相同）
        if self.use_random_pool:
            self.global_pool = RandomWeightedPool2d(sigma=sigma)
        else:
            # 兼容选项：使用确定性的平均池化
            self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # 在全连接层前加入可配置的 dropout，用于控制评分头的正则化强度
        #
        # 兼容性说明：
        # - 旧模型的 head 结构是 [Linear, GELU, Linear]，对应 state_dict key: score_head.fc.0 / .1 / .2
        # - 如果这里用 Identity 来“占位”，即便 dropout=0 也会让 Sequential 编号右移成 .3，导致旧 ckpt 无法加载
        # - 因此：dropout <= 0 时不插入任何模块，保持旧编号不变
        layers = [nn.Linear(dim, dim * 2)]
        if dropout and float(dropout) > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        layers.append(nn.GELU())
        layers.append(nn.Linear(dim * 2, 1))
        self.fc = nn.Sequential(*layers)
        # self.sigmoid = nn.Sigmoid()

    def _worstk_global_fusion(self, x):
        B, C, H, W = x.shape
        # 随机池化返回 [B, C, 1, 1]，需要 view 成 [B, C]
        # AdaptiveAvgPool2d 也返回 [B, C, 1, 1]，统一处理
        x_global = self.global_pool(x).view(B, C)
        if self.worst_k_ratio and self.worst_k_ratio < 1.0:
            # use reshape for safety (x may be non-contiguous depending on upstream ops)
            x_flat = x.reshape(B, C, -1)
            K = max(1, int(H * W * self.worst_k_ratio))
            # 使用 top-k（largest=True）而不是 bottom-k，让该分支选择数值最大的区域
            worst_k_vals, _ = torch.topk(x_flat, K, dim=-1, largest=True)
            x_worst = worst_k_vals.mean(dim=-1)
            return self.mix_lambda * x_global + (1.0 - self.mix_lambda) * x_worst
        return x_global

    def _worstk_global_fusion_and_mask(self, x):
        """
        Same as _worstk_global_fusion, but also returns a boolean mask indicating which
        spatial locations were selected as worst-K (per channel).

        Returns:
            x_wg: [B, C] pooled feature vector (global/worst-k fusion)
            worstk_mask: [B, C, H, W] bool mask (True where selected)
            worstk_stats: dict of small tensors/values for debugging
        """
        B, C, H, W = x.shape
        # 随机池化返回 [B, C, 1, 1]，需要 view 成 [B, C]
        # AdaptiveAvgPool2d 也返回 [B, C, 1, 1]，统一处理
        x_global = self.global_pool(x).view(B, C)

        # default: no worst-k (ratio>=1) -> empty mask
        worstk_mask = torch.zeros((B, C, H, W), device=x.device, dtype=torch.bool)
        worstk_stats = {"worst_k_ratio": float(self.worst_k_ratio or 0.0)}

        if self.worst_k_ratio and self.worst_k_ratio < 1.0:
            x_flat = x.reshape(B, C, -1)  # [B, C, HW]
            K = max(1, int(H * W * self.worst_k_ratio))
            # 使用 top-k（largest=True）而不是 bottom-k，让该分支选择数值最大的区域
            worst_k_vals, worst_k_idx = torch.topk(x_flat, K, dim=-1, largest=True)  # per-channel
            x_worst = worst_k_vals.mean(dim=-1)  # [B, C]
            x_wg = self.mix_lambda * x_global + (1.0 - self.mix_lambda) * x_worst

            # build boolean mask from indices
            mask_flat = torch.zeros((B, C, H * W), device=x.device, dtype=torch.bool)
            mask_flat.scatter_(2, worst_k_idx, True)
            worstk_mask = mask_flat.view(B, C, H, W)

            # lightweight stats for debugging/visualization
            worstk_stats.update(
                {
                    "worst_k_K": int(K),
                    "x_global": x_global.detach(),
                    "x_worst": x_worst.detach(),
                }
            )
            return x_wg, worstk_mask, worstk_stats

        return x_global, worstk_mask, worstk_stats

    def forward(self, x ,return_additional_features=False):
        # x: [B, C, H, W]
        B, C, H, W = x.shape

        if self.use_attention:
            attn_logits = self.attention_net(x)                  # [B, 1, H, W] 或 [B, C, H, W]
            temp = self.attn_temp.abs() + 1e-6
            
            if self.use_multi_channel_attention:
                # 多通道注意力：每个通道有独立的注意力图
                attn_logits_flat = attn_logits.view(B, C, -1)        # [B, C, H*W]
                attn_weights_flat = F.softmax(attn_logits_flat / temp, dim=-1)  # [B, C, H*W]
                attn_map = attn_weights_flat.view(B, C, H, W)        # [B, C, H, W], sum=1 over H*W per channel
                x_attn = torch.sum(x * attn_map, dim=(2, 3))       # [B, C]
            else:
                # 单通道注意力：所有通道共享同一个注意力图
                attn_logits_flat = attn_logits.view(B, 1, -1)        # [B, 1, H*W]
            attn_weights_flat = F.softmax(attn_logits_flat / temp, dim=-1)
            attn_map = attn_weights_flat.view(B, 1, H, W)        # [B, 1, H, W], sum=1 over H*W
            x_attn = torch.sum(x * attn_map, dim=(2, 3))       # [B, C]
            if self.use_worstk_with_attention:
                if return_additional_features:
                    x_wg, worstk_mask, worstk_stats = self._worstk_global_fusion_and_mask(x)
                else:
                    x_wg = self._worstk_global_fusion(x)
                x_pooled = self.attention_mix_lambda * x_attn + (1.0 - self.attention_mix_lambda) * x_wg
            else:
                x_pooled = x_attn
        else:
            if return_additional_features:
                x_pooled, worstk_mask, worstk_stats = self._worstk_global_fusion_and_mask(x)
            else:
                x_pooled = self._worstk_global_fusion(x)
            attn_map = None
        
        if return_additional_features:
            add_feat = x_pooled.clone()
            
        x = self.fc(x_pooled)
        # x = self.sigmoid(x)
        
        if return_additional_features:
            extras = {"feature_vec": add_feat}
            if self.use_attention:
                extras["attention_map"] = attn_map
            # expose worst-k selection for debugging (helps verify band/stripe bias)
            if "worstk_mask" in locals():
                extras["worstk_mask"] = worstk_mask
                extras["worstk_stats"] = worstk_stats
            return x, extras
        return x
    
    
class CrossAttention(nn.Module):
    """高性能Cross Attention使用scaled_dot_product_attention"""
    
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        
        # Query, Key, Value 投影层
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        # self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        # self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        
        # 输出投影层
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.attn_drop = attn_drop
        self.layer_norm = nn.LayerNorm(dim)

    def forward(self, query, key, value, attn_mask=None):
        """
        Args:
            query: [B, N_q, C] 查询张量
            key: [B, N_k, C] 键张量  
            value: [B, N_v, C] 值张量
            attn_mask: 注意力掩码
        Returns:
            output: [B, N_q, C] 输出张量
        """
        B, N_q, C = query.shape
        _, N_k, _ = key.shape
        _, N_v, _ = value.shape
        
        # 投影得到Q, K, V
        q = self.q_proj(query)  # [B, N_q, C]
        # k = self.k_proj(key)    # [B, N_k, C] 
        # v = self.v_proj(value)  # [B, N_v, C]
        # q=query 
        k=key # no need to project   
        v=value  
        
        # 重塑为多头格式 [B, num_heads, N, head_dim]
        q = q.view(B, N_q, self.num_heads, C // self.num_heads).transpose(1, 2)
        k = k.view(B, N_k, self.num_heads, C // self.num_heads).transpose(1, 2)
        v = v.view(B, N_v, self.num_heads, C // self.num_heads).transpose(1, 2)
        
        # 使用PyTorch的高性能scaled_dot_product_attention
        # 这个函数会自动选择最优的实现（Flash Attention, Memory Efficient等）
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query=q,
            key=k, 
            value=v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=False  # Cross attention通常不是因果的
        )
        
        # 重塑回原始格式 [B, N_q, C]
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, N_q, C)
        
        # 输出投影
        output = self.proj(attn_output)
        output = self.proj_drop(output)
        output = self.layer_norm(output)
        return output


import torch

def random_orthogonal_gaussian_vectors(n: int, c: int, scale: float = 1.0, device=None, dtype=torch.float32):
    """
    Generate n orthogonal vectors in R^c, with directions uniformly random (rotationally invariant),
    and optionally scaled by Gaussian-like magnitude (or fixed scale).

    NOTE:
      - If n > c, impossible → raise error.
      - Vectors are orthogonal: X^T X = diag(s^2) (if scale varies) or identity up to scale.
      - Due to rotational invariance of Gaussian, QR on Gaussian matrix gives uniform random orthogonal basis.

    Args:
        n (int): number of vectors (must be <= c)
        c (int): dimensionality of each vector
        scale (float or torch.Tensor): scalar or shape (n,) for per-vector scaling.
        device: torch device
        dtype: torch dtype

    Returns:
        torch.Tensor of shape (c, n) — each column is a vector.
    """
    if n > c:
        raise ValueError(f"Cannot have more orthogonal vectors ({n}) than dimension ({c}).")

    # Step 1: Sample a Gaussian matrix
    A = torch.randn(c, n, device=device, dtype=dtype)

    # Step 2: QR decomposition → Q has orthonormal columns
    Q, R = torch.linalg.qr(A)

    # Step 3 (optional): apply scaling to break unit norm, mimicking Gaussian magnitude
    # If you want true Gaussian norm: norm ~ chi(c), but for simplicity use fixed or random scale
    if isinstance(scale, (int, float)) and scale == 1.0:
        return Q  # orthonormal
    else:
        if isinstance(scale, (int, float)):
            s = torch.full((n,), scale, device=device, dtype=dtype)
        else:
            s = scale
        return Q * s.unsqueeze(0)  # broadcast scaling per column
 
import torch
import torch.nn as nn

class CayleyOrthogonalQuery(nn.Module):
    def __init__(self, feature_dim, num_queries):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_queries = num_queries
        
        # 我们需要一个 skew-symmetric (斜对称) 矩阵的参数
        # 只需要存储下三角或上三角即可，这里为了简单直接存储全矩阵并强制转换
        # 初始化非常重要：不要用纯随机，建议接近零，这样初始状态接近单位阵(Identity)
        self.param = nn.Parameter(torch.randn(feature_dim, feature_dim) * 0.01)
        
        # 缓存 Identity 矩阵以节省计算
        self.register_buffer("eye", torch.eye(feature_dim))

    def forward(self):
        """
        返回形状为 [num_queries, feature_dim] 的正交向量
        """
        # 1. 构造斜对称矩阵 K = (A - A^T) / 2
        # skew-symmetric 意味着 K^T = -K
        K = 0.5 * (self.param - self.param.T)
        
        # 2. Cayley 变换: Q = (I + K)^-1 (I - K)
        # 这生成了一个 feature_dim x feature_dim 的正交矩阵
        I = self.eye

        # 使用 solve 而不是 inv，数值上更稳定
        # 求解 (I + K) * Q = (I - K)
        # Note: torch.linalg.solve in fp16 -> cuSOLVER lu_factor_cusolver does not support Half.
        # Fix: cast to fp32 for solve, result back to model dtype.
        # For bf16 this is not needed (cuSOLVER supports it), but the cast overhead is negligible
        # so we apply it universally for robustness across precision modes.
        orig_dtype = self.param.dtype
        Q = torch.linalg.solve(I.to(torch.float32) + K.to(torch.float32), I.to(torch.float32) - K.to(torch.float32))
        Q = Q.to(orig_dtype)

        # 3. 截取前 num_queries 行作为我们的查询向量
        # 结果形状: [num_queries, feature_dim]
        # 由于 Q 是正交阵，其任意子集行也是相互正交的
        return Q[:self.num_queries, :] 
 
class DAGF(nn.Module):
    def __init__(self, model_name: str, 
                 device: str = "auto", 
                 visual_only: bool = True,
                 iqa_query:bool=True,
                 dpt_features: int=128,
                 score_head=None,
                 dpt_out_channels: List[int]=[128, 256, 512, 512],
                 outmap_channel=3,
                 use_attention_head: bool = False,
                 use_cayley: bool = True,
                 use_linear: bool = False,
                 pretrained: bool = True,
                 head_dropout: float = 0.0,
                 worst_k_ratio: float = 0.1,
                 worst_k_mix_lambda: float = 0.5,
                 use_worstk_with_attention: bool = False,
                 attention_mix_lambda: float = 0.5,
                 use_random_pool: bool = True,
                 use_multi_channel_attention: bool = False,
                 ):
        super(DAGF, self).__init__()
        self.use_cayley = use_cayley
        self.use_linear = use_linear
        self.model_name = model_name
        self.device = device
        self.visual_only = visual_only
        self.iqa_query = iqa_query
        self.dpt_features = dpt_features
        self.dpt_out_channels = dpt_out_channels  
        self.outmap_channel = outmap_channel 
        self.pretrained = pretrained
        self._load_model()
        self.intermediate_layer_idx = {
            's': [2, 5, 8, 11],
            'b': [2, 5, 8, 11], 
            'l': [4, 11, 17, 23], 
            'g': [9, 19, 29, 39]
        }
        
        # 评分头：将 head_dropout 传入，可由配置中的 drop_out 控制
        if score_head is not None:
            try:
                self.score_head = score_head(
                    outmap_channel,
                    use_attention=use_attention_head,
                    dropout=head_dropout,
                    worst_k_ratio=worst_k_ratio,
                    worst_k_mix_lambda=worst_k_mix_lambda,
                    use_worstk_with_attention=use_worstk_with_attention,
                    attention_mix_lambda=attention_mix_lambda,
                    use_random_pool=use_random_pool,
                    use_multi_channel_attention=use_multi_channel_attention,
                )
            except TypeError:
                # 兼容 simple_score_head 等仅接收 dim 的实现
                self.score_head = score_head(outmap_channel)
        else:
            self.score_head = None
        for key in self.intermediate_layer_idx.keys():
            q=key.lower() 
            if q in self.model.config.lower(): 
                self.encoder_idx = self.intermediate_layer_idx[key] 
                break  
        
    def _load_model(self):
        if self.model_name == "pe_core":    
            raise ValueError("The DAGF release supports the DINOv3 backbone. Set model.backbone: dinov3.")
        elif self.model_name == "dinov3":
            self.model = Dinov3Wrapper(config="dinov3_vitl16", device=self.device, visual_only=self.visual_only, preserve_resolution=True, pretrained=self.pretrained)

        for param in self.model.parameters(): #freeze  visual model  
            param.requires_grad = False 
            
        in_channels = self.model.get_feature_dim() 
        self.dense_prej=DPTHead(in_channels=in_channels, features=self.dpt_features, outmap_channel=self.outmap_channel,use_bn=True, out_channels=self.dpt_out_channels,use_out_conv2=False) 
        
        if self.use_linear:
            # 直接线性降维方式
            self.linear_conv = nn.Conv2d(self.dpt_features, self.outmap_channel, kernel_size=1)
        else:
            if self.use_cayley:
                self.query_generator = CayleyOrthogonalQuery(
                    feature_dim=self.dpt_features,    
                    num_queries=self.outmap_channel   
                )
            else:
                self.query_generator = nn.Parameter(torch.randn(self.outmap_channel, self.dpt_features))

            self.norm_query = nn.BatchNorm2d(self.dpt_features) 
            self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        
    def forward(self, image: Union[str, Image.Image, np.ndarray, torch.Tensor],return_additional_features=False):
        """
        Forward pass of the DAGF model.
        
        Args:
            image: Input image
            return_additional_features: Whether to return additional features
            
        Returns:
            out: Quality map logits (unbounded, apply sigmoid for visualization) [B, C, H, W]
            score: Scalar quality score [B, 1]
        """
        if hasattr(self.model, 'get_patch_size'):
            patch_size = self.model.get_patch_size()
        else:
            if self.model_name == "pe_core":
                patch_size = 14  # PE-Core默认patch size
            elif self.model_name == "dinov3":
                patch_size = 16  # Dinov3默认patch size 
        add_feats={}
        patch_h, patch_w = image.shape[-2] // patch_size, image.shape[-1] // patch_size
         
        intm = self.model.get_intermediate_layers(image, layer_idx=self.encoder_idx)
 
        # DPT处理
        out = self.dense_prej(intm, patch_h, patch_w)
        
        if self.use_linear:
            # 直接线性降维方式
            out_defect = self.linear_conv(out)
        else:
            out = self.norm_query(out)
            out_norm = F.normalize(out, dim=1)  # [1, 128, H, W], L2 norm along channel
            
            if self.use_cayley:
                orthogonal_queries = self.query_generator()
            else:
                orthogonal_queries = self.query_generator
            
            query_norm = F.normalize(orthogonal_queries, dim=1)

            # Cosine similarity via einsum
            out_defect = torch.einsum('bchw,qc->bqhw', out_norm, query_norm)*self.logit_scale.exp()   # [1, 3, H, W]
        
        overall_defect_map = torch.norm(out_defect, dim=1, keepdim=True)
        out_quality_logits = -out_defect # 简单的取反，Sigmoid(-x) = 1 - Sigmoid(x)
        
        # 计算分数 (Score Head 应该基于缺陷图还是质量图？)
        # 建议 Score Head 继续接收 defect map，因为它包含更直接的特征激活
        if self.score_head is not None:
            # score head 内部学出 "特征越强，分数越低" 的关系
            score = self.score_head(-out_quality_logits, return_additional_features)
            
            if return_additional_features:
                 score[1]["overall_defect_map"] = overall_defect_map
                 return (out_quality_logits, score[0]), score[1]
            return out_quality_logits, score # 返回的是 质量Logits 和 分数  
    
    def as_transform(self, *args, **kwargs):
        raise NotImplementedError("Use dagf.scripts.infer or call DAGF.forward directly.")
        
        
IQF = DAGF
