#!/usr/bin/env python3
"""
IQA损失函数和指标模块
包含各种损失函数、指标计算和相关工具函数

文件结构：
1. 基础类和工厂模式
2. 核心损失函数
3. 加权和高级损失函数  
4. 正则化损失函数
5. 组合损失函数
6. 指标计算类
7. 色彩空间转换和权重计算工具
8. 可视化工具
9. 便捷接口函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple, List
from abc import ABC, abstractmethod
import torchvision.transforms.functional as TF

__all__ = [
    # 基础类
    'IQALossBase',
    # 核心损失函数
    'RankingLoss', 'MSELoss', 'HuberLoss', 'ContrastiveLoss', 'FocalRankingLoss',
    # 加权和高级损失函数
    'WeightedRankingLoss', 'WeightedContrastiveLoss',
    # 正则化损失函数
    'SmoothRegularizationLoss', 'SparsityLoss', 'CovarianceRegularizationLoss', 'DeQATargetLoss',
    # 组合损失函数
    'CombinedLoss',
    # 指标计算
    'IQAMetrics',
    # 工厂和便捷函数
    'LossFactory', 'create_loss_function', 'setup_loss_and_metrics',
    # 工具函数
    'rgb_to_lab', 'compute_color_diff_weights', 'save_weight_visualization',
    # 通道统计约束
    'ChannelVarianceIncreaseLoss',
]


# ============================================================================
# 1. 基础类和工厂模式
# ============================================================================


class IQALossBase(ABC):
    """IQA损失函数基类"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    @abstractmethod
    def forward(self, good_scores: torch.Tensor, bad_scores: torch.Tensor, 
                targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        """计算损失"""
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """获取损失函数名称"""
        pass


# ============================================================================
# 2. 核心损失函数
# ============================================================================

class RankingLoss(IQALossBase):
    """排序损失函数 - 用于成对比较"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.margin = float(config.get('margin', 0.0))
        self.loss_fn = nn.MarginRankingLoss(margin=self.margin)
    
    def forward(self, good_scores: torch.Tensor, bad_scores: torch.Tensor, 
                targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        # y = 1 表示 good_scores > bad_scores
        y = torch.ones_like(good_scores, device=good_scores.device)
        return self.loss_fn(good_scores, bad_scores, y)
    
    def get_name(self) -> str:
        return f"RankingLoss(margin={self.margin})"


class MSELoss(IQALossBase):
    """均方误差损失 - 用于绝对分数预测"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.loss_fn = nn.MSELoss()
    
    def forward(self, good_scores: torch.Tensor, bad_scores: torch.Tensor, 
                targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        if targets is None:
            raise ValueError("MSELoss requires target scores")
        # 假设targets包含[good_targets, bad_targets]
        if targets.dim() == 2 and targets.size(1) == 2:
            good_targets, bad_targets = targets[:, 0], targets[:, 1]
            good_loss = self.loss_fn(good_scores, good_targets)
            bad_loss = self.loss_fn(bad_scores, bad_targets)
            return (good_loss + bad_loss) / 2
        else:
            # 单一目标，应用于good_scores
            return self.loss_fn(good_scores, targets)
    
    def get_name(self) -> str:
        return "MSELoss"


class HuberLoss(IQALossBase):
    """Huber损失 - 对异常值更鲁棒"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.delta = float(config.get('huber_delta', 1.0))
        self.loss_fn = nn.HuberLoss(delta=self.delta)
    
    def forward(self, good_scores: torch.Tensor, bad_scores: torch.Tensor, 
                targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        if targets is None:
            raise ValueError("HuberLoss requires target scores")
        # 与MSELoss类似的处理
        if targets.dim() == 2 and targets.size(1) == 2:
            good_targets, bad_targets = targets[:, 0], targets[:, 1]
            good_loss = self.loss_fn(good_scores, good_targets)
            bad_loss = self.loss_fn(bad_scores, bad_targets)
            return (good_loss + bad_loss) / 2
        else:
            return self.loss_fn(good_scores, targets)
    
    def get_name(self) -> str:
        return f"HuberLoss(delta={self.delta})"


class ContrastiveLoss(IQALossBase):
    """对比损失 - 适用于特征空间的质量对比"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.margin = float(config.get('margin', 1.0))
        self.temperature = float(config.get('temperature', 0.1))
    
    def forward(self, good_scores: torch.Tensor, bad_scores: torch.Tensor, 
                targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 计算相似度差异
        score_diff = good_scores - bad_scores
        # 鼓励好图分数高于坏图分数至少margin
        loss = F.relu(self.margin - score_diff).mean()
        return loss
    
    def get_name(self) -> str:
        return f"ContrastiveLoss(margin={self.margin})"


class FocalRankingLoss(IQALossBase):
    """Focal排序损失 - 专注于困难样本的排序损失"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.margin = float(config.get('margin', 0.0))
        self.alpha = float(config.get('focal_alpha', 0.25))
        self.gamma = float(config.get('focal_gamma', 2.0))
    
    def forward(self, good_scores: torch.Tensor, bad_scores: torch.Tensor, 
                targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 计算基础排序损失
        score_diff = good_scores - bad_scores - self.margin
        base_loss = F.relu(-score_diff)  # 当good_scores < bad_scores + margin时有损失
        
        # 计算focal权重 - 困难样本(损失大)权重更高
        focal_weight = self.alpha * (base_loss + 1e-8) ** self.gamma
        focal_loss = focal_weight * base_loss
        
        return focal_loss.mean()
    
    def get_name(self) -> str:
        return f"FocalRankingLoss(margin={self.margin}, alpha={self.alpha}, gamma={self.gamma})"


# ============================================================================
# 3. 正则化损失函数
# ============================================================================

class SmoothRegularizationLoss(IQALossBase):
    """平滑正则损失 - 独立损失函数
    
    数学公式: L_smooth = (1/2) × [Smooth(Q_good, W) + Smooth(Q_bad, W)]
    其中 Smooth(Q, W) = Σ [|∇_x Q| + |∇_y Q|]
    
    必需参数:
        - good_quality_maps: 优质图像质量评价图 [B, C, H, W]
        - bad_quality_maps: 退化图像质量评价图 [B, C, H, W] 
        - good_images: 优质图像 [B, 3, H, W]
        - bad_images: 退化图像 [B, 3, H, W]
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.sigma = float(config.get('weight_sigma', 1.0))
        self.color_space = config.get('color_space', 'lab')
        self.norm_method = config.get('norm_method', 'linear')
        self.norm_power = float(config.get('norm_power', 2.0))
        self.zscore_gain = float(config.get('zscore_gain', 2.0))
    
    def forward(self, good_scores: torch.Tensor, bad_scores: torch.Tensor, 
                targets: Optional[torch.Tensor] = None,
                good_images: Optional[torch.Tensor] = None,
                bad_images: Optional[torch.Tensor] = None,
                good_quality_maps: Optional[torch.Tensor] = None,
                bad_quality_maps: Optional[torch.Tensor] = None) -> torch.Tensor:
        """计算平滑正则损失"""
        if (good_quality_maps is None or bad_quality_maps is None ):
            raise ValueError("SmoothRegularizationLoss requires good_quality_maps, bad_quality_maps, good_images, and bad_images")
   
        # Apply sigmoid for smoothness calculation to operate in [0,1] space
        # This prevents penalizing large logit values if they are consistent
        good_quality_maps = torch.sigmoid(good_quality_maps)
        bad_quality_maps = torch.sigmoid(bad_quality_maps)

        def compute_gradient_penalty(quality_map):
            # 计算梯度
            grad_x = torch.abs(quality_map[:, :, :, 1:] - quality_map[:, :, :, :-1])
            grad_y = torch.abs(quality_map[:, :, 1:, :] - quality_map[:, :, :-1, :])
             
            smooth_penalty_x = grad_x.mean()
            smooth_penalty_y = grad_y.mean()
            
            return smooth_penalty_x + smooth_penalty_y
        
        # 确保质量评价图维度正确
        if good_quality_maps.dim() == 3:
            good_quality_maps = good_quality_maps.unsqueeze(1)
        if bad_quality_maps.dim() == 3:
            bad_quality_maps = bad_quality_maps.unsqueeze(1)
            
        good_smooth = compute_gradient_penalty(good_quality_maps)
        bad_smooth = compute_gradient_penalty(bad_quality_maps)
        
        # L_smooth = (1/2) × [Smooth(Q_good, W) + Smooth(Q_bad, W)]
        return (good_smooth + bad_smooth) / 2
    
    def get_name(self) -> str:
        return (f"SmoothRegularizationLoss(color={self.color_space}, "
                f"norm={self.norm_method})")


class SparsityLoss(IQALossBase):
    """稀疏损失 - 独立损失函数
    
    数学公式: L_sparse = |Q_avg - (1 - W)|₁
    其中 Q_avg = mean(Q_good, dim=channel)，W 是色域差异权重图
    
    必需参数:
        - good_quality_maps: 优质图像质量评价图 [B, C, H, W]
        - good_images: 优质图像 [B, 3, H, W]
        - bad_images: 退化图像 [B, 3, H, W]
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.sigma = float(config.get('weight_sigma', 1.0))
        self.color_space = config.get('color_space', 'lab')
        self.norm_method = config.get('norm_method', 'linear')
        self.norm_power = float(config.get('norm_power', 2.0))
        self.zscore_gain = float(config.get('zscore_gain', 2.0))
    
    def forward(self, good_scores: torch.Tensor, bad_scores: torch.Tensor, 
                targets: Optional[torch.Tensor] = None,
                good_images: Optional[torch.Tensor] = None,
                bad_images: Optional[torch.Tensor] = None,
                good_quality_maps: Optional[torch.Tensor] = None,
                bad_quality_maps: Optional[torch.Tensor] = None) -> torch.Tensor:
        """计算稀疏损失"""
        if (good_quality_maps is None or good_images is None or bad_images is None):
            raise ValueError("SparsityLoss requires good_quality_maps, good_images, and bad_images")
        
        # Apply sigmoid to quality maps to ensure they are in [0, 1] range for sparsity calculation
        # This handles the case where the model outputs logits
        good_quality_maps = torch.sigmoid(good_quality_maps)

        # 计算色域权重
        color_weights = compute_color_diff_weights(
            good_images, bad_images, 
            self.color_space, self.sigma, 
            self.norm_method, self.norm_power, self.zscore_gain
        )
        
        # 处理质量评价图的维度，计算通道平均 Q_avg
        if good_quality_maps.dim() == 4 and good_quality_maps.size(1) > 1:
            # 如果质量评价图有多个通道，取通道平均
            Q_avg = good_quality_maps.mean(dim=1, keepdim=True)
        else:
            Q_avg = good_quality_maps
        
        # 目标分数：(1 - W)，高差异区域 -> 低目标分数
        target_scores = 1.0 - color_weights
        
        # 确保尺寸匹配
        if target_scores.shape != Q_avg.shape:
            target_scores = F.interpolate(target_scores, size=Q_avg.shape[2:], 
                                        mode='bilinear', align_corners=False)
        
        # L_sparse = |Q_avg - (1 - W)|₁
        return F.l1_loss(Q_avg, target_scores)
    
    def get_name(self) -> str:
        return (f"SparsityLoss(color={self.color_space}, "
                f"norm={self.norm_method}, sigma={self.sigma})")


class CovarianceRegularizationLoss(IQALossBase):
    """特征协方差正则化损失 (Whitening Soft Constraint)
    L_cov = ||Cov(z) - I||_F^2
    
    Args:
        features: 特征张量 [B, C] 或 [B, C, H, W] 质量评价图
        feature_vec: 可选的特征向量 [B, C] (优先级更高)
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.eps = float(config.get('cov_eps', 1e-6))
        self.weight = float(config.get('cov_weight', 1.0))
        self.use_var = config.get('use_variance_constraint', False) 
        # Default variance target adjusted for logits (standard normal ~ 1.0)
        self.variance_tgt = float(config.get('variance_tgt', 1.0))
        self.variance_weight = float(config.get('variance_weight', 2.0))

    def forward(self, good_scores: torch.Tensor,
                bad_scores: torch.Tensor, 
                good_quality_maps: Optional[torch.Tensor] = None,
                bad_quality_maps: Optional[torch.Tensor] = None,
                targets: Optional[torch.Tensor] = None, 
                feature_vec: Optional[torch.Tensor] = None, 
                **kwargs) -> torch.Tensor:
        """计算协方差正则化损失
        
        优先使用 feature_vec，如果不存在则使用 quality_maps
        """
        # # 优先使用 feature_vec，否则使用 quality_maps
        # if feature_vec is not None:
        #     if feature_vec.dim() == 3 and feature_vec.size(2) == 1:
        #         z = feature_vec.squeeze(2)  # [B, C, 1] -> [B, C]
        #     elif feature_vec.dim() == 2:
        #         z = feature_vec  # [B, C]
        #     else:
        #         raise ValueError(f"feature_vec must be [B, C] or [B, C, 1], got {feature_vec.shape}")
        # el
        if good_quality_maps is not None and bad_quality_maps is not None:
            # 使用 quality_maps，转换为特征向量
            B,C,H,W = good_quality_maps.shape 
            z_good = good_quality_maps.permute(0, 2, 3, 1).reshape(-1, C)
            z_bad = bad_quality_maps.permute(0, 2, 3, 1).reshape(-1, C)
            z = torch.cat([z_good, z_bad], dim=0)  # [B*H*W*2, C]
        else:
            raise ValueError("CovarianceRegularizationLoss requires either feature_vec or both good_quality_maps and bad_quality_maps")
         
        B, C = z.shape
        if B <= 1:
            # 批次太小，返回零损失
            return torch.tensor(0.0, device=z.device, dtype=z.dtype)
        z-=0.5 
        # 减均值
        z_centered = z - z.mean(dim=0, keepdim=True)
        # 计算协方差矩阵 [C, C]
        cov = (z_centered.T @ z_centered) / (B - 1 + self.eps)
        # 与单位阵的差异
        identity = torch.eye(C, device=z.device, dtype=z.dtype)
        loss = torch.norm(cov - identity, p='fro') ** 2 / C
        
        # 约束var   
        if self.use_var: 
            var = torch.var(z, dim=0, unbiased=True)
            loss += torch.mean(F.relu(self.variance_tgt - var))*self.variance_weight
        return loss

    def get_name(self) -> str:
        return f"CovarianceRegularizationLoss(weight={self.weight})"


class ChannelVarianceIncreaseLoss(IQALossBase):
    """
    增大通道维的方差/标准差的约束（鼓励通道响应更“分化”）。

    形式（你提的 rule）：
      loss = ReLU(target_var - var)

    其中 var 为在通道维（dim=1）上的方差统计，默认对 (B, H, W) 取均值。

    说明：
    - 默认使用 **logits** 直接计算方差（不做 sigmoid），这样方差上限不被 [0,1] 限制；
      如果你希望对概率空间约束，可在 config 里设 use_sigmoid=true。
    - 如果同时提供 good_quality_maps / bad_quality_maps，会拼接后一起计算，梯度更稳定。

    可配置项（loss_config）：
      - target_var: float, 目标方差下界（默认 1.5）
      - use_sigmoid: bool, 是否对 quality maps 先 sigmoid（默认 False）
      - unbiased: bool, torch.var 的 unbiased 参数（默认 False）
      - eps: float, 数值稳定（默认 1e-6）
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.target_var = float(config.get("target_var", 1.5))
        self.use_sigmoid = bool(config.get("use_sigmoid", False))
        self.unbiased = bool(config.get("unbiased", False))
        self.eps = float(config.get("eps", 1e-6))

    def forward(
        self,
        good_scores: torch.Tensor,
        bad_scores: torch.Tensor,
        good_quality_maps: Optional[torch.Tensor] = None,
        bad_quality_maps: Optional[torch.Tensor] = None,
        feature_vec: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        # 兼容：如果提供 feature_vec（[B, C]），则在 C 维做方差
        if feature_vec is not None:
            z = feature_vec
            if z.dim() == 3 and z.size(-1) == 1:
                z = z.squeeze(-1)
            if z.dim() != 2:
                raise ValueError(f"feature_vec must be [B, C] (or [B, C, 1]), got {z.shape}")
            var = torch.var(z, dim=1, unbiased=self.unbiased)  # [B]
            var = var.mean()
            return F.relu(self.target_var - var + self.eps)

        # 默认：使用 quality maps 在通道维做方差
        if good_quality_maps is None and bad_quality_maps is None:
            return torch.tensor(0.0, device=bad_scores.device, dtype=bad_scores.dtype)

        maps = []
        if good_quality_maps is not None:
            maps.append(good_quality_maps)
        if bad_quality_maps is not None:
            maps.append(bad_quality_maps)
        q = torch.cat(maps, dim=0) if len(maps) > 1 else maps[0]

        if q.dim() == 3:
            q = q.unsqueeze(1)  # [B, 1, H, W]
        if q.dim() != 4:
            raise ValueError(f"quality_maps must be [B, C, H, W] (or [B, H, W]), got {q.shape}")

        if self.use_sigmoid:
            q = torch.sigmoid(q)

        # 通道方差：对每个空间位置计算 var over C，然后在 (B,H,W) 上求均值
        var_map = torch.var(q, dim=1, unbiased=self.unbiased)  # [B, H, W]
        var = var_map.mean()
        return F.relu(self.target_var - var + self.eps)

    def get_name(self) -> str:
        return f"ChannelVarianceIncreaseLoss(target_var={self.target_var}, sigmoid={self.use_sigmoid})"


class DeQATargetLoss(IQALossBase):
    """基于DeQA-Score的目标损失函数（简化版本）
    
    使用预训练的DeQA-Score模型作为教师，指导学生模型学习
    支持动态GPU/CPU切换，安全的显存管理
    
    配置选项:
        - keep_on_gpu: bool, 是否保持模型在GPU上 (默认: False)
          - True: 使用 'persistent' GPU策略，模型始终保持在GPU上
          - False: 使用 'dynamic' GPU策略，计算时加载到GPU，完成后移回CPU
        - gpu_strategy: str, 可以手动覆盖GPU策略 ('persistent', 'dynamic', 'cpu_only')
    
    可选参数:
        - good_images: 优质图像 [B, 3, H, W] (用于生成目标分数)
        - bad_images: 退化图像 [B, 3, H, W] (用于生成目标分数)
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.loss_weight = float(config.get('weight', 0.1))
        self.target_type = config.get('target_type', 'mse')  # 'mse', 'ranking', 'kl'
        self.temperature = float(config.get('temperature', 1.0))
        self.use_cache = config.get('use_cache', True)
        self.keep_on_gpu = config.get('keep_on_gpu', False)  # 新增选项：是否保持模型在GPU上
        
        # 根据keep_on_gpu选项决定GPU策略
        if self.keep_on_gpu:
            default_gpu_strategy = 'persistent'  # 保持在GPU上
        else:
            default_gpu_strategy = 'dynamic'     # 动态切换CPU/GPU
        
        # DeQA Teacher配置（简化版本）
        self._teacher_config = {
            'dtype': getattr(torch, config.get('deqa_dtype', 'float16')),
            'max_batch_size': config.get('max_batch_size', 64),
            'enable_gradient': config.get('enable_gradient', False),
            'gpu_strategy': config.get('gpu_strategy', default_gpu_strategy)
        }
        
        # 延迟初始化DeQA教师模型
        self._teacher = None
        
        # 简单缓存
        self._cache = {}
        self._max_cache_size = config.get('max_cache_size', 50)  # 减小缓存大小
        self._get_teacher()
        print(f"DeQATargetLoss initialized: weight={self.loss_weight}, "
              f"type={self.target_type}, keep_on_gpu={self.keep_on_gpu}, "
              f"gpu_strategy={self._teacher_config['gpu_strategy']}")
    
    def _get_teacher(self):
        """延迟加载教师模型"""
        if self._teacher is None:
            try:
                from .deqa_teacher_simple import DeQATeacher
                self._teacher = DeQATeacher(**self._teacher_config)
            except ImportError:
                import warnings
                warnings.warn("DeQA teacher module not available, using random targets")
                self._teacher = None
        return self._teacher
    
    def forward(self, good_scores: torch.Tensor, bad_scores: torch.Tensor, 
                targets: Optional[torch.Tensor] = None,
                good_images: Optional[torch.Tensor] = None,
                bad_images: Optional[torch.Tensor] = None,
                **kwargs) -> torch.Tensor:
        """计算DeQA目标损失
        
        优先使用good_images，如果不存在则使用bad_images
        如果都不存在则抛出错误
        """
        # 确定使用哪些图像和分数
        if good_images is not None:
            images = good_images
            student_scores = good_scores.half()
        elif bad_images is not None:
            images = bad_images  
            student_scores = bad_scores.half()
        else:
            raise ValueError("DeQATargetLoss requires either good_images or bad_images")
        
        # 获取教师模型
        teacher = self._get_teacher()

        # 检查缓存
        teacher_scores = None
        if self.use_cache:
            cache_key = self._get_cache_key(images)
            if cache_key in self._cache:
                teacher_scores = self._cache[cache_key]
        
        # 获取教师分数
        if teacher_scores is None:
            try:
                teacher_scores = teacher.get_scores(images, normalize=True)
                
                # 缓存结果
                if self.use_cache:
                    if len(self._cache) >= self._max_cache_size:
                        # 删除最旧的缓存项
                        oldest_key = next(iter(self._cache))
                        del self._cache[oldest_key]
                    self._cache[cache_key] = teacher_scores.detach().clone()
            except Exception as e:
                import warnings
                warnings.warn(f"DeQA teacher inference failed: {e}")
                return torch.tensor(0.0, device=student_scores.device, dtype=student_scores.dtype)
        
        # 确保设备一致
        if teacher_scores.device != student_scores.device:
            teacher_scores = teacher_scores.to(student_scores.device)
        
        # 计算损失
        if self.target_type == 'mse':
            loss = F.mse_loss(student_scores, teacher_scores)
        if self.target_type == 'l1l2':
            loss = F.smooth_l1_loss(student_scores, teacher_scores)+F.l1_loss(student_scores, teacher_scores)
        elif self.target_type == 'ranking':
            # 排序损失（需要batch size >= 2）
            if student_scores.size(0) >= 2:
                student_diff = student_scores.unsqueeze(1) - student_scores.unsqueeze(0)
                teacher_diff = teacher_scores.unsqueeze(1) - teacher_scores.unsqueeze(0)
                ranking_target = torch.sign(teacher_diff)
                loss = F.relu(1.0 - ranking_target * student_diff).mean()
            else:
                loss = F.mse_loss(student_scores, teacher_scores)
        elif self.target_type == 'kl':
            # KL散度损失
            student_soft = F.softmax(student_scores / self.temperature, dim=0)
            teacher_soft = F.softmax(teacher_scores / self.temperature, dim=0)
            loss = F.kl_div(student_soft.log(), teacher_soft, reduction='batchmean')
        else:
            raise ValueError(f"Unsupported target_type: {self.target_type}")

        return loss

    def _get_cache_key(self, images: torch.Tensor) -> str:
        """生成缓存键"""
        # 使用图像的哈希作为缓存键（简化版本）
        return str(hash(tuple(images.shape)) + hash(images.mean().item()))
    
    def clear_cache(self):
        """清理缓存"""
        self._cache.clear()
    
    def unload_teacher(self):
        """卸载教师模型"""
        if self._teacher is not None:
            self._teacher.unload_model()
            self._teacher = None
    
    def set_keep_on_gpu(self, keep_on_gpu: bool):
        """动态设置是否保持模型在GPU上
        
        Args:
            keep_on_gpu: True表示保持在GPU，False表示动态切换
        """
        self.keep_on_gpu = keep_on_gpu
        
        if self._teacher is not None:
            if keep_on_gpu:
                new_strategy = 'persistent'
            else:
                new_strategy = 'dynamic'
            
            self._teacher.set_gpu_strategy(new_strategy)
            print(f"DeQATargetLoss: keep_on_gpu set to {keep_on_gpu}, "
                  f"GPU strategy changed to {new_strategy}")
    
    def get_name(self) -> str:
        return f"DeQATargetLoss(weight={self.loss_weight}, type={self.target_type})"


class ATUIQPTargetLoss(IQALossBase):
    """基于ATUIQP的目标损失函数
    
    使用预训练的ATUIQP模型作为教师，指导学生模型学习
    支持动态GPU/CPU切换，安全的显存管理
    
    配置选项:
        - keep_on_gpu: bool, 是否保持模型在GPU上 (默认: False)
          - True: 使用 'persistent' GPU策略，模型始终保持在GPU上
          - False: 使用 'dynamic' GPU策略，计算时加载到GPU，完成后移回CPU
        - gpu_strategy: str, 可以手动覆盖GPU策略 ('persistent', 'dynamic', 'cpu_only')
    
    可选参数:
        - good_images: 优质图像 [B, 3, H, W] (用于生成目标分数)
        - bad_images: 退化图像 [B, 3, H, W] (用于生成目标分数)
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.loss_weight = float(config.get('weight', 0.1))
        self.target_type = config.get('target_type', 'mse')  # 'mse', 'ranking', 'kl'
        self.temperature = float(config.get('temperature', 1.0))
        self.keep_on_gpu = config.get('keep_on_gpu', False)  # 新增选项：是否保持模型在GPU上
        
        # ATUIQP Teacher配置
        self._teacher_config = {
            'gpu_strategy': config.get('gpu_strategy', 'dynamic' if not self.keep_on_gpu else 'persistent')
        }
        
        # 延迟初始化ATUIQP教师模型
        self._teacher = None
        
        self._get_teacher()
        print(f"ATUIQPTargetLoss initialized: weight={self.loss_weight}, "
              f"type={self.target_type}, keep_on_gpu={self.keep_on_gpu}, "
              f"gpu_strategy={self._teacher_config['gpu_strategy']}")
    
    def _get_teacher(self):
        """延迟加载教师模型"""
        if self._teacher is None:
            try:
                from atuiqp import Predictor
                self._teacher = Predictor()
            except ImportError:
                import warnings
                warnings.warn("ATUIQP module not available, using random targets")
                self._teacher = None
        return self._teacher
    
    def forward(self, good_scores: torch.Tensor, bad_scores: torch.Tensor, 
                targets: Optional[torch.Tensor] = None,
                good_images: Optional[torch.Tensor] = None,
                bad_images: Optional[torch.Tensor] = None,
                **kwargs) -> torch.Tensor:
        """计算ATUIQP目标损失
        
        优先使用good_images，如果不存在则使用bad_images
        如果都不存在则抛出错误
        """
        # 确定使用哪些图像和分数
        if good_images is not None:
            images = good_images
            student_scores = good_scores
        elif bad_images is not None:
            images = bad_images  
            student_scores = bad_scores
        else:
            raise ValueError("ATUIQPTargetLoss requires either good_images or bad_images")
        
        # 获取教师模型
        teacher = self._get_teacher()
        
        # 获取教师分数
        try:
            # 直接预测，假设teacher支持tensor输入
            teacher_scores = teacher.predict(images)
            
            if not isinstance(teacher_scores, torch.Tensor):
                teacher_scores = torch.tensor(teacher_scores, 
                                            device=student_scores.device, 
                                            dtype=student_scores.dtype)
                
        except Exception as e:
            import warnings
            warnings.warn(f"ATUIQP teacher inference failed: {e}")
            return torch.tensor(0.0, device=student_scores.device, dtype=student_scores.dtype)
        
        # 确保设备一致
        if teacher_scores.device != student_scores.device:
            teacher_scores = teacher_scores.to(student_scores.device)
        
        # 计算损失
        if self.target_type == 'mse':
            loss = F.mse_loss(student_scores, teacher_scores)
        elif self.target_type == 'l1':
            loss = F.l1_loss(student_scores, teacher_scores)
        elif self.target_type == 'smooth_l1':
            loss = F.smooth_l1_loss(student_scores, teacher_scores)
        elif self.target_type == 'ranking':
            # 排序损失（需要batch size >= 2）
            if student_scores.size(0) >= 2:
                student_diff = student_scores.unsqueeze(1) - student_scores.unsqueeze(0)
                teacher_diff = teacher_scores.unsqueeze(1) - teacher_scores.unsqueeze(0)
                ranking_target = torch.sign(teacher_diff)
                loss = F.relu(1.0 - ranking_target * student_diff).mean()
            else:
                loss = F.mse_loss(student_scores, teacher_scores)
        elif self.target_type == 'kl':
            # KL散度损失
            student_soft = F.softmax(student_scores / self.temperature, dim=0)
            teacher_soft = F.softmax(teacher_scores / self.temperature, dim=0)
            loss = F.kl_div(student_soft.log(), teacher_soft, reduction='batchmean')
        else:
            raise ValueError(f"Unsupported target_type: {self.target_type}")

        return loss

    def unload_teacher(self):
        """卸载教师模型"""
        if self._teacher is not None:
            # ATUIQP可能没有显式的卸载方法，这里只是清理引用
            self._teacher = None
    
    def get_name(self) -> str:
        return f"ATUIQPTargetLoss(weight={self.loss_weight}, type={self.target_type})"


# ============================================================================
# 4. 加权和高级损失函数
# ============================================================================

class WeightedRankingLoss(IQALossBase):
    """基于色域差异权重的排序损失 - 仅基础排序功能
    
    这个类现在只做基础排序损失，平滑和稀疏损失已分离为独立的损失函数
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.margin = float(config.get('margin', 0.0))
        self.base_loss_fn = nn.MarginRankingLoss(margin=self.margin)
    
    def forward(self, good_scores: torch.Tensor, bad_scores: torch.Tensor, 
                targets: Optional[torch.Tensor] = None,
                **kwargs) -> torch.Tensor:
        """计算基础排序损失
        
        Args:
            good_scores: 优质图池化分数 [B]（标量分数）
            bad_scores: 退化图池化分数 [B]（标量分数）
            targets: 目标值（可选）
            **kwargs: 其他参数（兼容性，但不使用）
        """
        # 基础排序损失 - 使用池化后的标量分数
        y = torch.ones_like(good_scores, device=good_scores.device)
        ranking_loss = self.base_loss_fn(good_scores, bad_scores, y)
        
        return ranking_loss
    
    def get_name(self) -> str:
        return f"WeightedRankingLoss(margin={self.margin})"


class WeightedContrastiveLoss(IQALossBase):
    """基于色域权重的对比损失
    
    必须提供所有参数：good_quality_maps, bad_quality_maps, good_images, bad_images
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.margin = float(config.get('margin', 1.0))
        self.sigma = float(config.get('weight_sigma', 1.0))
        self.weight_power = float(config.get('weight_power', 1.0))
        self.color_space = config.get('color_space', 'lab')
        self.norm_method = config.get('norm_method', 'linear')
        self.norm_power = float(config.get('norm_power', 2.0))
        self.zscore_gain = float(config.get('zscore_gain', 2.0))
        self.no_weight = config.get('no_weight', False)
    
    def forward(self, good_scores: torch.Tensor, bad_scores: torch.Tensor, 
                targets: Optional[torch.Tensor] = None,
                good_images: Optional[torch.Tensor] = None,
                bad_images: Optional[torch.Tensor] = None,
                good_quality_maps: Optional[torch.Tensor] = None,
                bad_quality_maps: Optional[torch.Tensor] = None,

                **kwargs) -> torch.Tensor:
        """计算色域权重增强的区域对比损失
        
        严格要求所有参数，不支持回退
        """
        # 严格参数检查 - 不支持回退
        if good_quality_maps is None or bad_quality_maps is None:
            raise ValueError("WeightedContrastiveLoss requires good_quality_maps and bad_quality_maps")
        
        if good_images is None or bad_images is None:
            raise ValueError("WeightedContrastiveLoss requires good_images and bad_images")
        if not self.no_weight:
        # 计算色域权重
            color_weights = compute_color_diff_weights(
                good_images, bad_images, 
                self.color_space, self.sigma, 
                self.norm_method, self.norm_power, self.zscore_gain
            )
            
            # 应用权重幂次
            if self.weight_power != 1.0:
                color_weights = torch.pow(color_weights, self.weight_power)
            
            # 直接使用多维质量图，不降维
            # good_quality_maps: [B, C, H, W]
            # bad_quality_maps: [B, C, H, W]
            
            # 确保 color_weights 与 quality_maps 的空间维度匹配
            if color_weights.shape[-2:] != good_quality_maps.shape[-2:]:
                color_weights = F.interpolate(color_weights, size=good_quality_maps.shape[-2:], 
                                            mode='bilinear', align_corners=False)
            
            # 确保 color_weights 能够广播到 quality_maps 的维度
            # color_weights: [B, 1, H, W] -> 广播到 [B, C, H, W]
            if color_weights.size(1) == 1 and good_quality_maps.size(1) > 1:
                color_weights = color_weights.expand(-1, good_quality_maps.size(1), -1, -1)
            
            # 计算多维空间对比损失：期望好图质量图分数 > 坏图质量图分数
            quality_diff = good_quality_maps - bad_quality_maps  # [B, C, H, W]
            spatial_contrast_loss = F.relu(self.margin - quality_diff) * color_weights
        else: 
            quality_diff = good_quality_maps - bad_quality_maps  # [B, C, H, W]
            spatial_contrast_loss = F.relu(self.margin - quality_diff) 
        
        return spatial_contrast_loss.mean()
    
    def get_name(self) -> str:
        return (f"WeightedContrastiveLoss(margin={self.margin}, "
                f"color={self.color_space}, norm={self.norm_method}, "
                f"sigma={self.sigma}, power={self.weight_power}, "
                f"zscore_gain={self.zscore_gain})")



# ============================================================================
# 5. 组合损失函数
# ============================================================================

class CombinedLoss(IQALossBase):
    """组合损失函数，支持多个损失函数的加权组合"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.loss_functions = []
        self.loss_weights = []
        
        # 解析损失函数列表配置
        losses_config = config.get('losses', [])
        if not losses_config:
            raise ValueError("CombinedLoss requires 'losses' list in config")
        
        # 延迟创建损失函数实例以避免循环依赖
        self.losses_config = losses_config
        self._initialized = False
    
    def _initialize_losses(self):
        """延迟初始化损失函数以避免循环依赖"""
        if self._initialized:
            return
            
        for loss_config in self.losses_config:
            loss_type = loss_config.get('type')
            loss_weight = float(loss_config.get('weight', 1.0))
            
            if loss_type is None:
                raise ValueError("Each loss in 'losses' list must have a 'type' field")
            
            # 创建单个损失函数实例
            loss_instance = LossFactory.create_loss(loss_config)
            
            self.loss_functions.append(loss_instance)
            self.loss_weights.append(loss_weight)
        
        self._initialized = True
    
    def forward(self, good_scores: torch.Tensor, bad_scores: torch.Tensor, 
                targets: Optional[torch.Tensor] = None, **kwargs) -> torch.Tensor:
        """计算所有损失函数的加权组合"""
        self._initialize_losses() # 确保损失函数实例已创建
        
        total_loss = 0.0
        loss_details = {}
        
        for i, (loss_fn, weight) in enumerate(zip(self.loss_functions, self.loss_weights)):
 
            filtered_kwargs = self._filter_kwargs_for_loss(loss_fn, kwargs)
             
            if targets is not None:
                filtered_kwargs['targets'] = targets
             
            loss_value = loss_fn.forward(good_scores, bad_scores, **filtered_kwargs)
            if loss_value.dtype != torch.float32:
                loss_value = loss_value.float()
            weighted_loss = weight * loss_value
            total_loss = total_loss + weighted_loss
            
            
            # 记录每个损失的详细信息（可用于调试）
            loss_details[f"loss_{loss_fn.__class__.__name__}"] = loss_value.item()
            loss_details[f"weighted_loss_{loss_fn.__class__.__name__}"] = weighted_loss.item()
        
        # 将详细信息存储为属性，供外部访问
        self.last_loss_details = loss_details
        
        return total_loss
    
    def _filter_kwargs_for_loss(self, loss_fn, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """为特定损失函数过滤kwargs参数"""
        import inspect
        
        # 获取损失函数forward方法的签名
        forward_signature = inspect.signature(loss_fn.forward)
        supported_params = set(forward_signature.parameters.keys())
        
        # 过滤kwargs，只保留损失函数支持的参数
        filtered_kwargs = {}
        for key, value in kwargs.items():
            if key in supported_params:
                filtered_kwargs[key] = value
        
        return filtered_kwargs
    
    def get_name(self) -> str:
        self._initialize_losses() # 确保损失函数实例已创建
        loss_names = []
        for loss_fn, weight in zip(self.loss_functions, self.loss_weights):
            loss_names.append(f"{weight:.3f}*{loss_fn.get_name()}")
        return f"CombinedLoss({' + '.join(loss_names)})"
    
    def get_loss_details(self) -> Dict[str, float]:
        """获取最后一次计算的损失详细信息"""
        return getattr(self, 'last_loss_details', {})


class ReconstructionCoverageLoss(IQALossBase):
    """
    迫使 N 个正交 Query 能够重构原始特征图。
    这保证了 Query 占据了特征空间的主成分 (Principal Components)。
    """
    def __init__(self, config):
        super().__init__(config)
        
    def forward(self, feature_map, query_vectors, **kwargs):
        """
        feature_map: [B, C_feat, H, W] (DPT输出的原始特征)
        query_vectors: [N_queries, C_feat] (Cayley生成的正交基)
        """
        # 1. 计算投影系数 (即 Heatmap Logits)
        # [B, C_feat, H, W] * [N, C_feat]^T -> [B, N, H, W]
        # 注意：这里要用未归一化的特征和Query，或者保持一致的归一化策略
        # 假设输入都已经 normalize 过了
        coefficients = torch.einsum('bchw,nc->bnhw', feature_map, query_vectors)
        
        # 2. 尝试用基向量重构特征
        # [B, N, H, W] * [N, C_feat] -> [B, C_feat, H, W]
        reconstructed_feature = torch.einsum('bnhw,nc->bchw', coefficients, query_vectors)
        
        # 3. 最小化重构误差 (MSE)
        # 这就是 PCA 的定义：最小化重构误差等价于最大化投影方差
        loss = F.mse_loss(reconstructed_feature, feature_map)
        
        return loss

class MaxVarianceCoverageLoss(IQALossBase):
    def forward(self, good_scores, bad_scores, bad_quality_maps=None, **kwargs):
        if bad_quality_maps is None:
            return torch.tensor(0.0, device=good_scores.device)
        
        # bad_quality_maps (logits) shape: [B, N_queries, H, W]
        # 我们希望这些 map 里包含的信息越多越好（能量越大越好）
        # 注意：这里不需要 sigmoid，直接用 logits 算能量梯度更直接
        
        # 计算每个 Query 在整个 Batch 上的平均激活强度 (L2 Norm)
        # 我们希望最大化这个值 -> 所以 Loss 是取负号
        energy = (bad_quality_maps ** 2).mean()
        
        # 权重通常很小，只要给一个梯度的方向即可
        return -energy
     
class DefectSmoothnessLoss(IQALossBase):
    def forward(self, good_scores, bad_scores, bad_quality_maps=None,good_quality_maps=None, **kwargs):
        if bad_quality_maps is None:
            raise ValueError("DefectSmoothnessLoss requires bad_quality_maps")
        # 必须先 Sigmoid，因为 Logits 的数值范围是无界的，直接算梯度会不稳定
        
        bad_quality_maps = torch.concat([good_quality_maps, bad_quality_maps], dim=0)
        Q = torch.sigmoid(bad_quality_maps)
        
        grad_x = torch.abs(Q[:, :, :, 1:] - Q[:, :, :, :-1])
        grad_y = torch.abs(Q[:, :, 1:, :] - Q[:, :, :-1, :])
        
        return (grad_x.mean() + grad_y.mean())
    
    def get_name(self): return "DefectSmoothnessLoss"
    
class DifferentialSparsityLoss(IQALossBase):
    """
    差分稀疏损失 (Differential Sparsity Loss)
    
    核心思想：
    不要强迫 BadMap 拟合 ColorDiff。
    而是强迫 (BadMap - GoodMap) 的增量去拟合 ColorDiff。
    
    这允许 GoodMap 和 BadMap 在共性缺陷区域同时保持高响应。GoodMap 和MadMap 是好图和坏图的的质量图，是用缺陷图取反得到的。  
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.sigma = float(config.get('weight_sigma', 1.0))
        self.color_space = config.get('color_space', 'lab')
        self.norm_method = config.get('norm_method', 'nonlinear') 
        self.norm_power = float(config.get('norm_power', 2.0))
        self.zscore_gain = float(config.get('zscore_gain', 2.0))
        
        # 一个微小的 L1 正则，防止热图整体漂移到全 1
        self.abs_sparsity_weight = float(config.get('abs_weight', 0.05))

    def forward(self, good_scores, bad_scores, 
                good_images=None, bad_images=None,
                good_quality_maps=None, bad_quality_maps=None, **kwargs):
        
        # 必须同时有 Good 和 Bad 的热图
        if (bad_quality_maps is None or good_quality_maps is None or 
            good_images is None or bad_images is None):
            return torch.tensor(0.0, device=good_scores.device)
        
        # 1. 获取缺陷概率 [0, 1]
        Q_bad = torch.sigmoid(bad_quality_maps)
        Q_good = torch.sigmoid(good_quality_maps)

        # 2. 计算 GT 差异图 (Color Difference)
        # 代表：坏图比好图"多"出来的失真程度
        target_diff = compute_color_diff_weights(
            good_images, bad_images, 
            self.color_space, self.sigma, 
            self.norm_method, self.norm_power, self.zscore_gain
        )
        
        # 空间对齐
        if target_diff.shape[-2:] != Q_bad.shape[-2:]:
            target_diff = F.interpolate(target_diff, size=Q_bad.shape[-2:], 
                                      mode='bilinear', align_corners=False)

        # 3. 计算预测的差异 (Predicted Difference)
        # 我们关注坏图比好图"多"出来的缺陷响应
        # 使用 ReLU 是因为我们假设坏图通常比好图差 (Ranking Logic)
        Q_diff = F.relu(Q_good - Q_bad) 
        
        # 4. 通道聚合：取最大响应通道作为该位置的缺陷强度
        # 我们假设任意通道的激活都代表缺陷
        if Q_diff.dim() == 4 and Q_diff.size(1) > 1:
            Q_diff_response, _ = Q_diff.max(dim=1, keepdim=True)
        else:
            Q_diff_response = Q_diff

        # 5. 核心损失：差分拟合
        # "预测的缺陷增量" 应该等于 "图像的视觉差异"
        diff_loss = F.mse_loss(Q_diff_response, target_diff)
        
        # 6. 辅助损失：弱绝对稀疏性 (Weak Absolute Sparsity)
        # 防止模型作弊：比如把 GoodMap 全设为 1，BadMap 全设为 1+Diff
        # 我们仍然希望在没有任何缺陷的地方，热图趋向于 0
        loss_good_saturate = 1.0 - Q_good.mean()
        loss_bad_saturate = 1.0 - Q_bad.mean()
        
        abs_loss = (loss_good_saturate + loss_bad_saturate) * 0.5
        
        # 组合
        return diff_loss + self.abs_sparsity_weight * abs_loss

    def get_name(self) -> str:
        return f"DifferentialSparsityLoss(sigma={self.sigma}, color={self.color_space}), norm={self.norm_method},abs_weight={self.abs_sparsity_weight}" 


class LocalDefectRankingLoss(IQALossBase):
    """
    基于合成缺陷 mask 的局部排序损失
    
    目标：
      - 只约束「坏图内部：缺陷区域 < 非缺陷区域」的相对关系
      - 通过每张图内部归一化，避免把整体好/坏分数拉亮或拉暗
    
    使用方式（典型）：
      - bad_quality_maps: 自监督缺陷图对应的质量图 logits [B, C, H, W]
      - defect_masks: 合成缺陷的二值 mask [B, 1, H, W]，1 为缺陷区域
    
    forward 需要从训练循环里额外传入：
      - bad_quality_maps=...
      - defect_masks=...
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        # 缺陷区域和背景区域的 margin，缺陷区域平均值应比背景低至少 margin
        self.margin = float(config.get("local_margin", 0.0))
        # 图内归一化方式：'center' 或 'zscore'
        self.normalize = config.get("normalize", "center")
        self.eps = 1e-6

    def _normalize_per_image(self, q: torch.Tensor) -> torch.Tensor:
        """
        对每张图做图内归一化，去掉整体亮度/偏移的自由度。
        q: [B, 1, H, W]
        """
        if self.normalize == "zscore":
            mean = q.mean(dim=(2, 3), keepdim=True)
            std = q.std(dim=(2, 3), keepdim=True)
            return (q - mean) / (std + self.eps)
        # 默认：零均值
        mean = q.mean(dim=(2, 3), keepdim=True)
        return q - mean

    def forward(
        self,
        good_scores: torch.Tensor,
        bad_scores: torch.Tensor,
        good_quality_maps: Optional[torch.Tensor] = None,
        bad_quality_maps: Optional[torch.Tensor] = None,
        defect_masks: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        # 只依赖 bad_quality_maps 和 defect_masks，不改变全局排序损失的行为
        if bad_quality_maps is None or defect_masks is None:
            # 如果没有提供局部信息，则不产生额外损失
            return torch.tensor(0.0, device=bad_scores.device, dtype=bad_scores.dtype)

        Q_bad = torch.sigmoid(bad_quality_maps)

        # 如果有多通道质量图，先做通道平均
        if Q_bad.dim() == 4 and Q_bad.size(1) > 1:
            Q_bad = Q_bad.mean(dim=1, keepdim=True)  # [B, 1, H, W]

        # 对每张图做图内归一化，避免整体亮/暗作弊
        Q_norm = self._normalize_per_image(Q_bad)

        # 对齐 mask 的空间尺寸
        if defect_masks.dim() == 3:
            defect_masks = defect_masks.unsqueeze(1)
        if defect_masks.shape[-2:] != Q_norm.shape[-2:]:
            defect_masks = F.interpolate(
                defect_masks.float(),
                size=Q_norm.shape[-2:],
                mode="nearest",
            )
        else:
            defect_masks = defect_masks.float()

        B = Q_norm.size(0)
        Q_flat = Q_norm.view(B, -1)
        m_flat = defect_masks.view(B, -1)

        # 缺陷区域 & 背景区域像素数
        defect_cnt = m_flat.sum(dim=1)  # [B]
        bg_cnt = (1.0 - m_flat).sum(dim=1)  # [B]

        # 避免除零：对于没有缺陷的样本，loss 记为 0
        valid_defect = defect_cnt > 0.5
        valid_bg = bg_cnt > 0.5
        valid = valid_defect & valid_bg
        if not valid.any():
            return torch.tensor(0.0, device=bad_scores.device, dtype=bad_scores.dtype)

        # 按 mask 求平均
        defect_mean = (Q_flat * m_flat).sum(dim=1) / (defect_cnt + self.eps)  # [B]
        bg_mean = (Q_flat * (1.0 - m_flat)).sum(dim=1) / (bg_cnt + self.eps)  # [B]

        # 只对有有效缺陷的样本计算 loss
        defect_mean = defect_mean[valid]
        bg_mean = bg_mean[valid]

        # 我们希望：缺陷区域 < 背景区域 - margin
        per_sample_loss = F.relu(defect_mean - bg_mean + self.margin)
        return per_sample_loss.mean()

    def get_name(self) -> str:
        return f"LocalDefectRankingLoss(margin={self.margin}, norm={self.normalize})"


class IntraMapContrastLoss(IQALossBase):
    """
    Mask-free 的图内局部对比约束，用 Top-K/Bottom-K 统计避免“整体抬高”。
    
    直觉：
      - 对 bad 图：希望存在明显的“局部低质量区域”（Bottom-K）相对背景（Top-K）有足够落差
      - 对 good 图：希望整体更均匀，不要出现过强的对比（避免假缺陷）
    
    该损失只依赖 quality maps，不需要 defect mask / 合成缺陷类型。
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.topk_ratio = float(config.get("topk_ratio", 0.10))
        self.bottomk_ratio = float(config.get("bottomk_ratio", 0.10))
        self.bad_margin = float(config.get("bad_margin", 0.15))
        self.good_max_contrast = float(config.get("good_max_contrast", 0.05))
        
        # 可选：限制整体均值过高（只做 hinge cap，不会推高整体）
        self.mean_cap_bad = config.get("mean_cap_bad", None)
        self.mean_cap_good = config.get("mean_cap_good", None)
        self.mean_cap_weight = float(config.get("mean_cap_weight", 0.0))
        
        self.channel_reduce = config.get("channel_reduce", "mean")  # mean|max
        self.eps = 1e-6

    def _reduce_channels(self, q: torch.Tensor) -> torch.Tensor:
        # q: [B, C, H, W] -> [B, 1, H, W]
        if q.dim() == 3:
            return q.unsqueeze(1)
        if q.size(1) == 1:
            return q
        if self.channel_reduce == "max":
            return q.max(dim=1, keepdim=True).values
        return q.mean(dim=1, keepdim=True)

    def _top_bottom_contrast(self, q01: torch.Tensor) -> torch.Tensor:
        """
        q01: [B, 1, H, W] in [0,1]
        returns: contrast per sample [B] = mean(TopK) - mean(BottomK)
        """
        B = q01.size(0)
        q_flat = q01.view(B, -1)
        n = q_flat.size(1)
        k_hi = max(1, int(round(self.topk_ratio * n)))
        k_lo = max(1, int(round(self.bottomk_ratio * n)))
        k_hi = min(k_hi, n)
        k_lo = min(k_lo, n)

        top_vals = torch.topk(q_flat, k=k_hi, dim=1, largest=True, sorted=False).values
        bot_vals = torch.topk(q_flat, k=k_lo, dim=1, largest=False, sorted=False).values
        return top_vals.mean(dim=1) - bot_vals.mean(dim=1)

    def _mean_cap_loss(self, q01: torch.Tensor, cap) -> torch.Tensor:
        if cap is None or self.mean_cap_weight <= 0:
            return torch.tensor(0.0, device=q01.device, dtype=q01.dtype)
        mean = q01.mean(dim=(1, 2, 3))
        return F.relu(mean - float(cap)).mean()

    def forward(
        self,
        good_scores: torch.Tensor,
        bad_scores: torch.Tensor,
        good_quality_maps: Optional[torch.Tensor] = None,
        bad_quality_maps: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if good_quality_maps is None or bad_quality_maps is None:
            return torch.tensor(0.0, device=bad_scores.device, dtype=bad_scores.dtype)

        Qg = torch.sigmoid(good_quality_maps)
        Qb = torch.sigmoid(bad_quality_maps)
        Qg = self._reduce_channels(Qg)
        Qb = self._reduce_channels(Qb)

        contrast_g = self._top_bottom_contrast(Qg)  # [B]
        contrast_b = self._top_bottom_contrast(Qb)  # [B]

        # bad: contrast should be large enough (存在明显“局部坏”)
        loss_bad = F.relu(self.bad_margin - contrast_b).mean()
        # good: contrast should be small (避免假缺陷)
        loss_good = F.relu(contrast_g - self.good_max_contrast).mean()

        loss_cap = self._mean_cap_loss(Qb, self.mean_cap_bad) + self._mean_cap_loss(Qg, self.mean_cap_good)
        return loss_bad + loss_good + self.mean_cap_weight * loss_cap

    def get_name(self) -> str:
        return (f"IntraMapContrastLoss(top={self.topk_ratio}, bottom={self.bottomk_ratio}, "
                f"bad_m={self.bad_margin}, good_max={self.good_max_contrast}, "
                f"cap_w={self.mean_cap_weight})")

class QualityRankingLoss(IQALossBase):
    """
    质量图排序损失 (纯数据驱动，无人工设计算子)
    
    逻辑：
    1. Good Image 的热图应该尽可能亮 (接近 1)。
    2. Bad Image 的热图应该比 Good Image 暗 (Energy_Bad < Energy_Good)。
    3. 不需要计算具体的 ColorDiff 或 GradientDiff，让模型自己去寻找导致能量下降的特征。
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        # Margin: 坏图的平均质量至少要比好图低多少？
        # 如果是轻微增强，margin 可以小一点 (0.05)；如果是明显降质，可以大一点 (0.1)
        self.margin = float(config.get('map_margin', 0.1)) 
        
        # 控制 Good Map 趋向于 1 的权重
        self.saturation_weight = float(config.get('sat_weight', 0.1))

    def forward(self, good_scores, bad_scores, 
                good_quality_maps=None, bad_quality_maps=None, **kwargs):
        
        if good_quality_maps is None or bad_quality_maps is None:
            return torch.tensor(0.0, device=good_scores.device)
        
        # Q 是质量图：1=好，0=坏
        Q_good = torch.sigmoid(good_quality_maps)
        Q_bad = torch.sigmoid(bad_quality_maps)
        
        # 1. 计算平均能量 (Global Quality Energy)
        # 也可以只计算 Top-K 区域的能量，防止背景干扰，但 Mean 最稳健
        E_good = Q_good.mean(dim=(1, 2, 3)) # [B]
        E_bad = Q_bad.mean(dim=(1, 2, 3))   # [B]
        
        # 2. Map Ranking Loss (核心)
        # 目标：E_good > E_bad + margin
        # 如果坏图依然很亮 (E_bad 很大)，Loss 就会惩罚它
        loss_rank = F.relu(E_bad + self.margin - E_good).mean()
        
        # 3. Good Map Saturation (辅助)
        # 鼓励好图的质量图趋向于 1 (高亮)
        # 如果没有这一项，模型可能会通过让 E_good=0.1, E_bad=0.0 来满足排序，
        # 但我们需要 E_good 接近 1.0
        loss_sat = 1.0 - E_good.mean()
        
        return loss_rank + self.saturation_weight * loss_sat

    def get_name(self) -> str:
        return f"QualityRankingLoss(margin={self.margin})"
    
    
class MapRankingLoss(IQALossBase):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.margin = float(config.get('map_margin', 0.1)) 

    def forward(self, good_scores, bad_scores, 
                good_quality_maps=None, bad_quality_maps=None, **kwargs):
        
        if good_quality_maps is None or bad_quality_maps is None:
            return torch.tensor(0.0, device=good_scores.device)
        
        # Q 是质量图：1=亮(好)，0=黑(坏)
        Q_good = torch.sigmoid(good_quality_maps) # [B, C, H, W]
        Q_bad = torch.sigmoid(bad_quality_maps)   # [B, C, H, W]
        
        # 1. 计算通道平均能量 (合并通道)
        E_good = Q_good.mean(dim=1) # [B, H, W]
        E_bad = Q_bad.mean(dim=1)   # [B, H, W]
        
        # 2. Ranking Loss (相对约束)
        # 像素级对比：要求同一位置的 good 能量 > bad 能量 + margin
        # 注意：这里直接用 E_good 和 E_bad，没有去均值！
        loss_rank = F.relu(E_bad + self.margin - E_good).mean()
          
        return loss_rank

    def get_name(self) -> str:
        return f"MapRankingLoss(m={self.margin}, "
# ============================================================================
# 6. 指标计算类
# ============================================================================

class IQAMetrics:
    """IQA指标计算类"""
    
    @staticmethod
    def score_from_output(outputs: torch.Tensor) -> torch.Tensor:
        """从模型输出计算标量质量分数
        
        适配DAGF的输出格式：(quality_map, pooled_score)
        其中第一项是质量评价图，第二项是平均池化后的分数
        返回形状[B]的分数张量
        """
        if isinstance(outputs, tuple) and len(outputs) >= 2:
            # DAGF格式：(quality_map, pooled_score)
            # 第二项是平均池化后的分数，直接使用
            pooled_score = outputs[1]
            if pooled_score.dim() == 2 and pooled_score.size(1) == 1:
                # [B, 1] -> [B]
                return pooled_score.squeeze(1)
            elif pooled_score.dim() == 1:
                # [B] - 已经是标量分数
                return pooled_score
            else:
                # 其他情况，展平后取平均
                return pooled_score.view(pooled_score.size(0), -1).mean(dim=1)
        elif isinstance(outputs, tuple):
            # 如果是tuple但只有一个元素，使用第一个
            outputs = outputs[0]
        
        # 处理非tuple的情况（向后兼容）
        if outputs.dim() == 4:
            # [B, C, H, W] - 特征图，取全局平均
            return outputs.mean(dim=(1, 2, 3))
        elif outputs.dim() == 2:
            # [B, C] - 特征向量，取平均
            return outputs.mean(dim=1)
        elif outputs.dim() == 1:
            # [B] - 已经是标量分数
            return outputs
        else:
            # 其他情况，展平后取平均
            return outputs.view(outputs.size(0), -1).mean(dim=1)
    
    @staticmethod
    def pair_accuracy(good_scores: torch.Tensor, bad_scores: torch.Tensor) -> torch.Tensor:
        """计算成对准确率"""
        return (good_scores > bad_scores).float().mean()
    
    @staticmethod
    def ranking_correlation(predicted_scores: torch.Tensor, 
                          ground_truth_scores: torch.Tensor,
                          method: str = 'spearman') -> float:
        """计算排序相关性
        
        Args:
            predicted_scores: 预测分数
            ground_truth_scores: 真实分数
            method: 'spearman' 或 'kendall'
        """
        try:
            import scipy.stats as stats
            pred_np = predicted_scores.detach().cpu().numpy()
            gt_np = ground_truth_scores.detach().cpu().numpy()
            
            if method == 'spearman':
                correlation, _ = stats.spearmanr(pred_np, gt_np)
            elif method == 'kendall':
                correlation, _ = stats.kendalltau(pred_np, gt_np)
            else:
                raise ValueError(f"Unsupported correlation method: {method}")
            
            import numpy as np
            return float(correlation) if not np.isnan(correlation) else 0.0
        except ImportError:
            # 如果没有scipy，返回简化的相关性计算
            return IQAMetrics._simple_correlation(predicted_scores, ground_truth_scores)
    
    @staticmethod
    def _simple_correlation(x: torch.Tensor, y: torch.Tensor) -> float:
        """简化的皮尔逊相关系数计算"""
        x_mean = x.mean()
        y_mean = y.mean()
        
        numerator = ((x - x_mean) * (y - y_mean)).sum()
        denominator = torch.sqrt(((x - x_mean) ** 2).sum() * ((y - y_mean) ** 2).sum())
        
        if denominator == 0:
            return 0.0
        
        return float(numerator / denominator)
    
    @staticmethod
    def mean_absolute_error(predicted_scores: torch.Tensor, 
                           ground_truth_scores: torch.Tensor) -> float:
        """计算平均绝对误差"""
        return F.l1_loss(predicted_scores, ground_truth_scores).item()
    
    @staticmethod
    def root_mean_square_error(predicted_scores: torch.Tensor, 
                              ground_truth_scores: torch.Tensor) -> float:
        """计算均方根误差"""
        return torch.sqrt(F.mse_loss(predicted_scores, ground_truth_scores)).item()


# ============================================================================
# 7. 工厂模式和便捷接口
# ============================================================================

class LossFactory:
    """损失函数工厂类"""
    
    _loss_registry = {
        'ranking': RankingLoss,
        'mse': MSELoss,
        'huber': HuberLoss,
        'contrastive': ContrastiveLoss,
        'focal_ranking': FocalRankingLoss,
        'weighted_ranking': WeightedRankingLoss,
        'weighted_contrastive': WeightedContrastiveLoss,
        'smooth_regularization': SmoothRegularizationLoss,
        'sparsity': SparsityLoss,
        'combined': CombinedLoss,
        'covariance_regularization': CovarianceRegularizationLoss,
        'channel_variance_increase': ChannelVarianceIncreaseLoss,
        'deqa_target': DeQATargetLoss,
        # 向后兼容
        'lab_weighted_ranking': WeightedRankingLoss,
        'lab_weighted_contrastive': WeightedContrastiveLoss,
        'defect_smoothness': DefectSmoothnessLoss,
        'differential_sparsity': DifferentialSparsityLoss,
        'atuiqp_target': ATUIQPTargetLoss, 
        'map_ranking': MapRankingLoss,
        'quality_ranking': QualityRankingLoss, 
        'local_defect_ranking': LocalDefectRankingLoss,
        'intra_map_contrast': IntraMapContrastLoss,
    }
    
    @classmethod
    def create_loss(cls, loss_config: Dict[str, Any]) -> IQALossBase:
        """创建损失函数实例
        
        Args:
            loss_config: 损失函数配置字典，包含'type'字段
        
        Returns:
            损失函数实例
        """
        loss_type = loss_config.get('type', 'ranking')
        
        if loss_type not in cls._loss_registry:
            available_losses = ', '.join(cls._loss_registry.keys())
            raise ValueError(f"Unsupported loss type: {loss_type}. "
                           f"Available losses: {available_losses}")
        
        loss_class = cls._loss_registry[loss_type]
        return loss_class(loss_config)
    
    @classmethod
    def register_loss(cls, name: str, loss_class: type):
        """注册新的损失函数类"""
        cls._loss_registry[name] = loss_class
    
    @classmethod
    def list_available_losses(cls) -> list:
        """列出所有可用的损失函数"""
        return list(cls._loss_registry.keys())


def create_loss_function(config: Dict[str, Any]) -> IQALossBase:
    """便捷函数：创建损失函数
    
    支持两种配置模式：
    1. 单一损失函数：loss: {type: 'ranking', ...}
    2. 多损失函数组合：losses: [{type: 'ranking', weight: 1.0, ...}, ...]
    """
    # 检查是否有多损失函数配置
    if 'losses' in config:
        # 多损失函数模式
        combined_config = {
            'type': 'combined',
            'losses': config['losses']
        }
        return LossFactory.create_loss(combined_config)
    else:
        # 单一损失函数模式（向后兼容）
        loss_config = config.get('loss', {})
        return LossFactory.create_loss(loss_config)


# 为了保持向后兼容性，提供旧式接口
def setup_loss_and_metrics(config: Dict[str, Any]) -> Tuple[IQALossBase, str]:
    """设置损失函数和指标（向后兼容接口）
    
    Returns:
        (loss_function, loss_type)
    """
    loss_function = create_loss_function(config)
    loss_type = config.get('loss', {}).get('type', 'ranking')
    return loss_function, loss_type


# ============================================================================
# 8. 色彩空间转换和权重计算工具
# ============================================================================

# 缓存LAB转换矩阵避免重复计算
_LAB_TRANSFORM_MATRIX = None

def rgb_to_lab(rgb_tensor: torch.Tensor) -> torch.Tensor:
    """
    将RGB张量转换为LAB色彩空间（优化版本，使用缓存矩阵）
    
    Args:
        rgb_tensor: RGB图像张量 [B, 3, H, W]，值域[0, 1]
    
    Returns:
        lab_tensor: LAB色彩空间张量 [B, 3, H, W]
    """
    global _LAB_TRANSFORM_MATRIX
    
    # 确保输入是浮点型并在有效范围内
    rgb = torch.clamp(rgb_tensor.float(), 0.0, 1.0)
    
    # RGB to XYZ - 使用缓存的转换矩阵
    if _LAB_TRANSFORM_MATRIX is None or _LAB_TRANSFORM_MATRIX.device != rgb.device:
        _LAB_TRANSFORM_MATRIX = torch.tensor([
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041]
        ], dtype=rgb.dtype, device=rgb.device)
    
    # 展平RGB进行矩阵乘法 [B*H*W, 3]
    B, C, H, W = rgb.shape
    rgb_flat = rgb.permute(0, 2, 3, 1).reshape(-1, 3)
    
    # 应用gamma校正
    rgb_linear = torch.where(rgb_flat > 0.04045,
                           torch.pow((rgb_flat + 0.055) / 1.055, 2.4),
                           rgb_flat / 12.92)
    
    # RGB to XYZ
    xyz_flat = torch.matmul(rgb_linear, _LAB_TRANSFORM_MATRIX.T)
    
    # 确保XYZ值为非负
    xyz_flat = torch.clamp(xyz_flat, min=0.0)
    
    # XYZ归一化到D65白点（在f_xyz函数前进行）
    xyz_n = xyz_flat / torch.tensor([0.95047, 1.0, 1.08883], 
                                   dtype=xyz_flat.dtype, device=xyz_flat.device)
    
    # XYZ to LAB
    def f_xyz(t):
        return torch.where(t > 0.008856,
                          torch.pow(torch.clamp(t, min=0.0), 1/3),
                          (7.787 * t) + (16/116))
    
    fx = f_xyz(xyz_n[:, 0])
    fy = f_xyz(xyz_n[:, 1])
    fz = f_xyz(xyz_n[:, 2])
    
    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)
    
    lab_flat = torch.stack([L, a, b], dim=1)
    lab = lab_flat.reshape(B, H, W, 3).permute(0, 3, 1, 2)
    
    return lab


def compute_color_diff_weights(good_images: torch.Tensor, 
                              bad_images: torch.Tensor,
                              color_space: str = 'lab',
                              sigma: float = 2.0,
                              norm_method: str = 'linear',
                              norm_power: float = 2.0,
                              zscore_gain: float = 2.0) -> torch.Tensor:
    """
    计算基于色域差异的关注权重
    
    Args:
        good_images: 优质图像 [B, 3, H, W]，可能经过ImageNet标准化
        bad_images: 退化图像 [B, 3, H, W]，可能经过ImageNet标准化
        color_space: 色彩空间选择 'lab' 或 'rgb'
        sigma: 高斯核标准差，用于权重平滑
        norm_method: 归一化方法 'linear', 'nonlinear' 或 'zscore_sigmoid'
        norm_power: 非线性归一化的幂次
        zscore_gain: Z-score sigmoid归一化的增益参数
    
    Returns:
        weights: 归一化的权重图 [B, 1, H, W]，值域[0, 1]
    """
    # 检测并反标准化ImageNet标准化的图像
    good_images_norm = _denormalize_if_needed(good_images)
    bad_images_norm = _denormalize_if_needed(bad_images)
    
    if color_space.lower() == 'lab':
        # 转换到LAB色彩空间
        good_color = rgb_to_lab(good_images_norm)
        bad_color = rgb_to_lab(bad_images_norm)
    elif color_space.lower() == 'rgb':
        # 直接使用RGB色彩空间
        good_color = good_images_norm
        bad_color = bad_images_norm
    else:
        raise ValueError(f"Unsupported color space: {color_space}. Use 'lab' or 'rgb'.")
    
    # 计算色彩空间的欧氏距离（模长差）
    color_diff = torch.sqrt(torch.sum((good_color - bad_color) ** 2, dim=1, keepdim=True))
    
    # 应用高斯平滑减少噪声（带安全回退）
    if sigma > 0:
        kernel_size = round(6 * sigma + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        try:
            color_diff = TF.gaussian_blur(color_diff, kernel_size, sigma)
        except Exception:
            # 如果 Gaussian blur 失败，使用简单的平均池化作为回退
            import warnings
            warnings.warn("Gaussian blur failed, using average pooling fallback", RuntimeWarning)
            color_diff = F.avg_pool2d(color_diff, kernel_size=3, stride=1, padding=1)
    
    # 归一化到[0, 1]范围
    B = color_diff.shape[0]
    for i in range(B):
        min_val = color_diff[i].min()
        max_val = color_diff[i].max()
        if max_val > min_val:
            if norm_method.lower() == 'linear':
                # 线性归一化
                color_diff[i] = (color_diff[i] - min_val) / (max_val - min_val)
            elif norm_method.lower() == 'nonlinear':
                # 非线性归一化：先线性归一化，再应用幂函数
                normalized = (color_diff[i] - min_val) / (max_val - min_val)
                color_diff[i] = torch.pow(normalized, norm_power)
            elif norm_method.lower() == 'zscore_sigmoid':
                # Z-score标准化后sigmoid压缩
                mean_val = color_diff[i].mean()
                std_val = color_diff[i].std()
                if std_val > 1e-8:
                    z_scored = (color_diff[i] - mean_val) / std_val
                    color_diff[i] = torch.sigmoid(z_scored * zscore_gain)
                else:
                    color_diff[i] = torch.zeros_like(color_diff[i])
            else:
                raise ValueError(f"Unsupported norm_method: {norm_method}. Use 'linear', 'nonlinear', or 'zscore_sigmoid'.")
        else:
            # 如果最大值等于最小值，说明没有变化，权重设为0
            color_diff[i] = torch.zeros_like(color_diff[i])
    
    return color_diff


def _denormalize_if_needed(images: torch.Tensor) -> torch.Tensor:
    """
    检测并反标准化ImageNet标准化的图像
    
    Args:
        images: 图像张量 [B, 3, H, W]
    
    Returns:
        denormalized_images: 反标准化后的图像张量，值域[0, 1]
    """
    # 检测是否需要反标准化 - 基于数值范围判断
    # ImageNet标准化后的图像通常在[-2.5, 2.5]范围内
    # 而正常图像在[0, 1]范围内
    min_val = images.min().item()
    max_val = images.max().item()
    
    # 如果数值范围超出[0, 1]或者存在负值，认为是标准化过的
    if min_val < -0.1 or max_val > 1.1:
        # ImageNet标准化参数
        imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
        imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
        
        denormalized = images * imagenet_std + imagenet_mean
        denormalized = torch.clamp(denormalized, 0.0, 1.0)
        return denormalized
    else:
        # 已经是正常化的图像，直接返回
        return torch.clamp(images, 0.0, 1.0)



# 为了向后兼容，保留旧函数名
def compute_lab_diff_weights(good_images: torch.Tensor, 
                           bad_images: torch.Tensor,
                           sigma: float = 1.0) -> torch.Tensor:
    """向后兼容的LAB权重计算函数"""
    return compute_color_diff_weights(good_images, bad_images, 'lab', sigma, 'linear', 2.0, 2.0)


# ============================================================================
# 9. 可视化工具
# ============================================================================

def save_weight_visualization(good_image: torch.Tensor, 
                            bad_image: torch.Tensor,
                            weights: torch.Tensor,
                            filename: str):
    """保存权重可视化图"""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        
        # 转换为numpy数组用于显示
        good_np = good_image[0].permute(1, 2, 0).detach().cpu().numpy()
        bad_np = bad_image[0].permute(1, 2, 0).detach().cpu().numpy()
        weights_np = weights[0, 0].detach().cpu().numpy()
        
        # 创建子图
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        # 好图像
        axes[0].imshow(good_np)
        axes[0].set_title('Good Image')
        axes[0].axis('off')
        
        # 退化图像
        axes[1].imshow(bad_np)
        axes[1].set_title('Degraded Image')
        axes[1].axis('off')
        
        # 权重图
        im2 = axes[2].imshow(weights_np, cmap='hot', vmin=0, vmax=1)
        axes[2].set_title('Weight Map')
        axes[2].axis('off')
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
        
        # 叠加显示
        overlay = good_np * 0.7 + plt.cm.hot(weights_np)[:, :, :3] * 0.3
        axes[3].imshow(overlay)
        axes[3].set_title('Overlay')
        axes[3].axis('off')
        
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"权重可视化已保存到: {filename}")
        
    except Exception as e:
        print(f"保存权重可视化失败: {e}")


