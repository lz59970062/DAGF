#!/usr/bin/env python3
"""
GuideNet training script based on Accelerate.
支持单卡/多卡训练、断点续训、wandb日志
"""

import os
USE_WANDB = os.getenv("WANDB_DISABLED", "false").lower() not in {"1", "true", "yes"}

import sys
import yaml
import logging
import argparse
import math
import time
import copy
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from PIL import Image

from accelerate import Accelerator
from accelerate.utils import set_seed
from accelerate.logging import get_logger

import wandb
from timm.utils import AverageMeter
import os
import sys 
logger = get_logger(__name__)

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from dagf.train.transforms import (
    SafeColorJitter, CenterSquareCrop, RandomSafeCenterSquareCrop,
    SynchronizedTransforms, create_synchronized_transforms,
    create_train_transforms, create_val_transforms, get_interpolation_mode
)

from dagf.train.collate import dynamic_pair_collate, noref_pairs_collate
from dagf.data import build_pairs_dataset
from dagf.train.losses import create_loss_function, IQAMetrics

try:
    from dagf.data import PairsDataset, CompositeDataset
    from dagf.models.dagf import DAGF, IQF, score_head, simple_score_head
    HAVE_PAIRS = True
except Exception as e:
    logger.error(f"Failed to import DAGF model or pairs dataset: {e}")
    HAVE_PAIRS = False
    DAGF = None
    IQF = None

@dataclass
class TrainingState:
    """训练状态管理"""
    epoch: int = 0
    step: int = 0
    best_pair_acc: float = 0.0
    best_epoch: int = 0

class IQATrainer:
    """IQA 训练器"""
    
    def __init__(self, config_path: str, resume_from: Optional[str] = None):
        """
        初始化训练器
        
        Args:
            config_path: 配置文件路径
            resume_from: 断点续训练路径
        """
        # 保存配置文件路径
        self.config_path = config_path
        # 加载配置
        self.config = self._load_config(config_path)
        # 去除蒸馏相关
        # 初始化 Accelerator
        self._setup_accelerator()
        
        # 设置随机种子
        set_seed(self.config['system']['seed'])
        
        # 训练状态
        self.state = TrainingState()
        
        # 初始化组件
        self._setup_logging()
        self._setup_model()
        # self._setup_teacher_model()  # removed
        self._setup_data()
        self._setup_optimizer_and_scheduler()
        self._setup_loss_and_metrics()
        
        # 准备训练
        self._prepare_training()
        
        # 断点续训练 - 只有明确指定了resume_from才恢复
        if resume_from:
            self._resume_training(resume_from)
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """加载配置文件"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    
    def _setup_logging(self):
        """设置日志和 wandb"""
        if self.accelerator.is_main_process:
            # 设置日志级别
            logfile = self.config['checkpoint']['save_dir'] + '/training.log'
            # 如果日志文件不存在则创建
            logdir = os.path.dirname(logfile)
            os.makedirs(logdir, exist_ok=True)
            if not os.path.exists(logfile):
                open(logfile, 'a').close()
            
            # 拷贝配置文件到checkpoint目录
            import shutil
            config_filename = os.path.basename(self.config_path)
            dest_config_path = os.path.join(logdir, config_filename)
            try:
                shutil.copy2(self.config_path, dest_config_path)
                logger.info(f"配置文件已拷贝到: {dest_config_path}")
            except Exception as e:
                logger.warning(f"拷贝配置文件失败: {e}")
            
            # 设置控制台日志输出
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            console_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", 
                                                datefmt="%H:%M:%S")
            console_handler.setFormatter(console_formatter)
            
            # 设置文件日志输出
            file_handler = logging.FileHandler(logfile)
            file_handler.setLevel(logging.INFO)
            file_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s", 
                                             datefmt="%m/%d/%Y %H:%M:%S")
            file_handler.setFormatter(file_formatter)
            
            # 配置根日志器
            root_logger = logging.getLogger()
            root_logger.setLevel(logging.INFO)
            # 清除已有的处理器
            for handler in root_logger.handlers[:]:
                root_logger.removeHandler(handler)
            # 添加新的处理器
            root_logger.addHandler(console_handler)
            root_logger.addHandler(file_handler)
            # 初始化 trackers (wandb 和/或 TensorBoard)
            init_kwargs = {}
            
            # wandb 配置
            if self.config['logging']['use_wandb'] and USE_WANDB:
                wandb_config = self.config['logging']['wandb']
                init_kwargs["wandb"] = {
                    "entity": wandb_config['entity'],
                    "name": wandb_config['name'],
                    "tags": wandb_config['tags'],
                    "notes": wandb_config['notes']
                }
            
            # TensorBoard 配置
            if self.config['logging'].get('use_tensorboard', False):
                # 对于 TensorBoard，Accelerate 会使用 project_dir 作为基础目录
                # 我们可以通过 init_kwargs 传递其他参数，但不是 log_dir
                init_kwargs["tensorboard"] = {}
                
                # 获取配置的日志目录信息（用于显示给用户）
                tensorboard_config = self.config['logging'].get('tensorboard', {})
                configured_log_dir = tensorboard_config.get('log_dir', './logs/tensorboard')
                logger.info(f"TensorBoard 将使用 Accelerate 管理的日志目录")
                logger.info(f"使用以下命令查看 TensorBoard: tensorboard --logdir {self.config['checkpoint']['save_dir']}")
            
            # 初始化 trackers
            if init_kwargs:
                project_name = "dagf-training"
                if self.config['logging']['use_wandb'] and USE_WANDB:
                    project_name = self.config['logging']['wandb']['project']
                
                try:
                    # 为了避免 NumPy 2.0 和 TensorBoard 的兼容性问题，
                    # 我们需要传递一个简化的配置给 TensorBoard
                    tb_config = None
                    if self.config['logging'].get('use_tensorboard', False):
                        # 只传递基本的数字和字符串配置，避免复杂的嵌套结构
                        tb_config = {
                            'batch_size': self.config['training']['batch_size'],
                            'learning_rate': self.config['training']['learning_rate'],
                            'num_epochs': self.config['training']['num_epochs'],
                            'model_name': self.config['model']['name'],
                        }
                    
                    self.accelerator.init_trackers(
                        project_name=project_name,
                        config=tb_config if self.config['logging'].get('use_tensorboard', False) else self.config,
                        init_kwargs=init_kwargs
                    )
                except Exception as e:
                    logger.warning(f"TensorBoard 初始化失败，可能是 NumPy 2.0 兼容性问题: {e}")
                    logger.info("尝试仅启用 wandb...")
                    # 如果 TensorBoard 初始化失败，尝试只用 wandb
                    if self.config['logging']['use_wandb'] and USE_WANDB and "wandb" in init_kwargs:
                        wandb_only_kwargs = {"wandb": init_kwargs["wandb"]}
                        self.accelerator.init_trackers(
                            project_name=project_name,
                            config=self.config,
                            init_kwargs=wandb_only_kwargs
                        )
                    else:
                        logger.warning("无法初始化任何 tracker，将继续训练但不记录日志")
    
    def _setup_accelerator(self):
        """设置分布式训练"""
        config = self.config
        precision_policy = 'fp16' if config['training']['mixed_precision'] else 'no'
        
        # 确定要使用的 tracker
        log_with = []
        if config['logging']['use_wandb'] and USE_WANDB:
            log_with.append("wandb")
        if config['logging'].get('use_tensorboard', False):
            log_with.append("tensorboard")
        
        # 如果没有启用任何 tracker，设置为 None
        log_with = log_with if log_with else None
        
        # 设置分布式训练
        if config.get('distributed', {}).get('find_unused_parameters', False):
            # 如果模型使用MoE，需要特殊处理
            self.accelerator = Accelerator(
                mixed_precision=precision_policy,
                gradient_accumulation_steps=config['advanced']['gradient_accumulation_steps'],
                log_with=log_with,
                project_dir=config['checkpoint']['save_dir'],
                split_batches=True,  # 有助于处理不同大小的批次 
            )
        else:
            self.accelerator = Accelerator(
                mixed_precision=precision_policy,
                gradient_accumulation_steps=config['advanced']['gradient_accumulation_steps'],
                log_with=log_with,
                project_dir=config['checkpoint']['save_dir'],
            )
    
    def _setup_model(self):
        """设置模型"""
        model_config = self.config['model']
        
        if model_config['name'].lower() in ['dagf', 'uwiqf', 'iqf']:
            # 检查DAGF模型是否可用
            if not HAVE_PAIRS or DAGF is None:
                raise RuntimeError('DAGF model not available. Please check dagf.models.dagf import.')
            
            # 使用 DAGF 模型（质量特征提取），输出为特征图
            backbone = model_config.get('backbone', 'pe_core')
            iqa_query = model_config.get('iqa_query', True)
            dpt_features = model_config.get('dpt_features', 128)
            dpt_out_channels = model_config.get('dpt_out_channels', [128, 256, 512, 512])
            qmap_channels = model_config.get('qmap_channels', 32)
            use_attention_head = model_config.get("use_attention_head", False)
            use_cayley = model_config.get("use_cayley", True)
            use_linear = model_config.get("use_linear", False)
            pretrained = model_config.get("pretrained", True)
            head_dropout = model_config.get("drop_out", 0.0)
            worst_k_ratio = model_config.get("worst_k_ratio", 0.1)
            worst_k_mix_lambda = model_config.get("worst_k_mix_lambda", 0.5)
            use_worstk_with_attention = model_config.get("use_worstk_with_attention", False)
            attention_mix_lambda = model_config.get("attention_mix_lambda", 0.5)
            use_random_pool = model_config.get("use_random_pool", True)
            use_multi_channel_attention = model_config.get("use_multi_channel_attention", False)
            score_head_cls =simple_score_head if model_config.get("use_simple_head", False) else score_head
            if 'device' in model_config:
                device = model_config.get('device', 'auto')
            else:
                device = 'auto'
            model = DAGF(
                model_name=backbone,
                device=device,
                visual_only=True,
                iqa_query=iqa_query,
                dpt_features=dpt_features,
                dpt_out_channels=dpt_out_channels,
                score_head =score_head_cls , 
                outmap_channel=qmap_channels,
                use_attention_head=use_attention_head,
                use_cayley=use_cayley,
                use_linear=use_linear,
                pretrained=pretrained,
                head_dropout=head_dropout,
                worst_k_ratio=worst_k_ratio,
                worst_k_mix_lambda=worst_k_mix_lambda,
                use_worstk_with_attention=use_worstk_with_attention,
                attention_mix_lambda=attention_mix_lambda,
                use_random_pool=use_random_pool,
                use_multi_channel_attention=use_multi_channel_attention,
            )
        else:
            raise ValueError('DAGF trainer currently expects model.name to be "dagf"')
    
        
        
        self.model = model
        
        # 模型编译 (PyTorch 2.0+)
        if self.config['system']['compile_model'] and hasattr(torch, 'compile'):
            self.model = torch.compile(self.model)
        
        # 设置 cudnn
        if self.config['system']['benchmark']:
            torch.backends.cudnn.benchmark = True
        if self.config['system']['deterministic']:
            torch.backends.cudnn.deterministic = True

 
    
    def _setup_data(self):
        """设置数据加载器"""  
        # 数据变换
        aug_config = self.config['training']['augmentation']
        
        # 训练变换
        train_transforms = self._create_train_transforms(aug_config)
        # 验证变换
        val_transforms = self._create_val_transforms(aug_config)
        
        # 数据集
        dataset_cfg = self.config.get('dataset', {})
        self.pairs_mode = True  # IQA 仅使用配对或伪标签对
        
        if self.pairs_mode:
            if not HAVE_PAIRS:
                raise RuntimeError('PairsDataset not available. Ensure dagf.data and dagf.models.dagf are importable.')

            train_dataset = build_pairs_dataset(self.config.get('dataset', {}), aug_config, 'train', train_transforms)
            logger.info("已启用同步变换，确保好图和坏图使用相同的随机裁剪参数")
        else:
            raise ValueError('IQA trainer expects pairs_yaml dataset configuration')
        
        # 验证集处理
        if self.pairs_mode:
            val_cfg = dataset_cfg.get('val', {})
            if val_cfg and len(val_cfg.get('yamls', []) or []) > 0:
                val_dataset = build_pairs_dataset(self.config.get('dataset', {}), aug_config, 'val', val_transforms)
                logger.info("使用配对 YAML 验证集")
            else:
                # 使用训练集的一小部分作为验证
                logger.warning("未配置配对验证集，使用训练集子集作为验证")
                # 创建一个带有验证变换的验证数据集
                # 关键点：即使复用 train split 的 YAML，也必须禁用 dynamic_size，
                # 否则 DataLoader 默认 collate 会拿到 PIL.Image 而不是 Tensor
                aug_config_no_dynamic = copy.deepcopy(aug_config)
                if isinstance(aug_config_no_dynamic.get('train_aug', {}), dict):
                    aug_config_no_dynamic['train_aug'] = dict(aug_config_no_dynamic['train_aug'])
                    aug_config_no_dynamic['train_aug']['dynamic_size'] = False

                val_dataset = build_pairs_dataset(self.config.get('dataset', {}), aug_config_no_dynamic, 'train', val_transforms)
                # 限制验证集大小
                val_size = min(5000, len(val_dataset))
                val_indices = list(range(0, len(val_dataset), max(1, len(val_dataset) // max(1, val_size))))[:val_size]
                val_dataset = torch.utils.data.Subset(val_dataset, val_indices)
        else:
            raise ValueError('IQA trainer expects pairs_yaml dataset configuration')
        
        if self.pairs_mode:
            logger.info(f"训练集: {len(train_dataset)} 对样本")
            logger.info(f"验证集: {len(val_dataset)} 对样本")
        else:
            logger.info(f"训练集: {len(train_dataset)} 样本, {getattr(train_dataset, 'classes', None) and len(train_dataset.classes) or 1000} 类别")
            logger.info(f"验证集: {len(val_dataset)} 样本")
        
        # 计算每个GPU的批次大小
        world_size = self.accelerator.num_processes
        per_device_batch_size = self.config['training']['batch_size'] // world_size
        
        # 数据加载器
        use_dynamic = aug_config.get('train_aug', {}).get('dynamic_size', False)
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=per_device_batch_size,
            shuffle=True,
            num_workers=self.config['training']['num_workers'],
            pin_memory=self.config['training']['pin_memory'],
            drop_last=True,
            prefetch_factor=2, 
            collate_fn=dynamic_pair_collate(aug_config) if use_dynamic else noref_pairs_collate
        )

        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=per_device_batch_size,
            shuffle=False,
            num_workers=self.config['training']['num_workers'],
            pin_memory=self.config['training']['pin_memory'],
            collate_fn=noref_pairs_collate,
        )
        
        # IQA 不使用 Mixup/CutMix
        self.mixup_fn = None
    
    def _create_train_transforms(self, aug_config):
        """使用工厂函数创建训练变换。"""
        return create_train_transforms(
            img_size=aug_config['image_size'],
            interpolation=aug_config.get('interpolation', 'bilinear'),
            use_random_crop=bool(aug_config.get('train_aug', {}).get('random_crop', True)),
            jitter_ratio=0.2,
        )

    def _dynamic_size_collate_fn(self, batch):
        """
        动态尺寸的collate函数，每个batch使用不同的图像尺寸
        在训练时随机选择图像尺寸，提高模型对不同分辨率的适应性
        """
        import random
        aug_config = self.config['training']['augmentation']
        size_options = aug_config.get('train_aug', {}).get('size_options', [336, 364, 392, 384, 448, 504])
        selected_size = random.choice(size_options)
        base_tfm = create_train_transforms(
            img_size=selected_size,
            interpolation=aug_config.get('interpolation', 'bilinear'),
            use_random_crop=True,
            jitter_ratio=0.2,
        )
        sync_good, sync_bad = create_synchronized_transforms(base_tfm.transforms, base_tfm.transforms)
        
        # 处理batch中的每个样本
        processed_batch = []
        for good_img, bad_img, info in batch:
            # 应用动态变换
            good_processed = sync_good(good_img)
            bad_processed = sync_bad(bad_img)
            processed_batch.append((good_processed, bad_processed, info))
        
        # 使用默认的collate函数处理
        from torch.utils.data._utils.collate import default_collate
        return default_collate(processed_batch)

    def _create_val_transforms(self, aug_config):
        """使用工厂函数创建验证变换。"""
        return create_val_transforms(
            img_size=aug_config['image_size'],
            interpolation=aug_config.get('interpolation', 'bilinear'),
        )
    
    def _get_interpolation(self, aug_config):
        """获取插值方法"""
        interp_map = {
            'bilinear': transforms.InterpolationMode.BILINEAR,
            'bicubic': transforms.InterpolationMode.BICUBIC,
            'nearest': transforms.InterpolationMode.NEAREST,
        }
        return interp_map.get(aug_config['interpolation'], transforms.InterpolationMode.BILINEAR)
    
    def _setup_optimizer_and_scheduler(self):
        """设置优化器和学习率调度器"""
        opt_config = self.config['training']['optimizer']
        
        # 优化器
        if opt_config['type'] == 'sgd':
            self.optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=float(self.config['training']['learning_rate']),
                momentum=float(self.config['training']['momentum']),
                weight_decay=float(self.config['training']['weight_decay']),
                nesterov=opt_config['nesterov']
            )
        elif opt_config['type'] == 'adam':
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=float(self.config['training']['learning_rate']),
                weight_decay=float(self.config['training']['weight_decay']),
                eps=float(opt_config['eps']),
                betas=opt_config['betas']
            )
        elif opt_config['type'] == 'adamw':
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=float(self.config['training']['learning_rate']),
                weight_decay=float(self.config['training']['weight_decay']),
                eps=float(opt_config['eps']),
                betas=opt_config['betas']
            )
        else:
            raise ValueError(f"Unsupported optimizer: {opt_config['type']}")
        
        # 学习率调度器
        lr_config = self.config['training']['lr_scheduler']
        num_epochs = self.config['training']['num_epochs']
        steps_per_epoch = len(self.train_loader)
        total_steps = num_epochs * steps_per_epoch
        warmup_steps = lr_config['warmup_epochs'] * steps_per_epoch
        
        if lr_config['type'] == 'onecycle': 
            from torch.optim.lr_scheduler import OneCycleLR
            self.scheduler = OneCycleLR(
                self.optimizer,
                max_lr=self.config['training']['learning_rate'],
                total_steps=total_steps,
                pct_start=self.config['training']['lr_scheduler']['pct_start'],
                div_factor=100,
            )
        elif lr_config['type'] == 'cosine':
            from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
            
            # 创建warmup调度器：从min_lr线性增加到base_lr
            warmup_scheduler = LinearLR(
                self.optimizer,
                start_factor=float(lr_config['min_lr']) / float(self.config['training']['learning_rate']),
                end_factor=1.0,
                total_iters=warmup_steps
            )
            
            # 创建cosine退火调度器：从base_lr衰减到min_lr
            cosine_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps - warmup_steps,
                eta_min=float(lr_config['min_lr'])
            )
            
            # 组合调度器
            self.scheduler = SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_steps]
            )
            
        elif lr_config['type'] == 'step':
            from torch.optim.lr_scheduler import LinearLR, StepLR, SequentialLR
            
            # warmup
            warmup_scheduler = LinearLR(
                self.optimizer,
                start_factor=float(lr_config['min_lr']) / float(self.config['training']['learning_rate']),
                end_factor=1.0,
                total_iters=warmup_steps
            )
            
            # step decay
            step_scheduler = StepLR(
                self.optimizer,
                step_size=lr_config['step_size'] * steps_per_epoch,
                gamma=float(lr_config['gamma'])
            )
            
            self.scheduler = SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, step_scheduler],
                milestones=[warmup_steps]
            )
            
        elif lr_config['type'] == 'multistep':
            from torch.optim.lr_scheduler import LinearLR, MultiStepLR, SequentialLR
            
            # warmup
            warmup_scheduler = LinearLR(
                self.optimizer,
                start_factor=float(lr_config['min_lr']) / float(self.config['training']['learning_rate']),
                end_factor=1.0,
                total_iters=warmup_steps
            )
            
            # multistep decay
            milestone_steps = [m * steps_per_epoch - warmup_steps for m in lr_config['milestones']]
            multistep_scheduler = MultiStepLR(
                self.optimizer,
                milestones=milestone_steps,
                gamma=float(lr_config['gamma'])
            )
            
            self.scheduler = SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, multistep_scheduler],
                milestones=[warmup_steps]
            )
        else:
            self.scheduler = None
    
    def _setup_loss_and_metrics(self):
        """设置损失函数和评估指标（IQA）"""
        # 使用新的损失函数工厂
        self.loss_function = create_loss_function(self.config)
        
        # 检查是否需要加权损失的额外参数
        self.needs_weighted_params = self._check_needs_weighted_params()
        
        logger.info(f"使用损失函数: {self.loss_function.get_name()}")
        
        # 指标计算器
        self.metrics = IQAMetrics()
    
    def _check_needs_weighted_params(self) -> bool:
        """检查损失函数是否需要加权损失的额外参数（图像和质量评价图）"""
        # 需要额外参数的损失函数类型
        needs_extra_params = [
            'weighted_ranking',
            'weighted_contrastive',
            'smooth_regularization',
            'sparsity',
            'defect_smoothness',
            'differential_sparsity',
            # map-based regularizers (need quality maps; some also use images/masks)
            'covariance_regularization',
            'map_ranking',
            'quality_ranking',
            'local_defect_ranking',
            'intra_map_contrast',
        ]
        
        # 单一损失函数配置
        if 'loss' in self.config:
            loss_type = self.config['loss'].get('type', 'ranking')
            return loss_type in needs_extra_params
        
        # 多损失函数配置
        elif 'losses' in self.config:
            for loss_config in self.config['losses']:
                loss_type = loss_config.get('type', 'ranking')
                if loss_type in needs_extra_params:
                    return True
            return False
        
        # 默认情况
        return False
    
    def _prepare_training(self):
        """准备训练 - 使用 accelerate"""
        # 准备模型、优化器、数据加载器和调度器（无蒸馏）
        if self.scheduler is not None:
            self.model, self.optimizer, self.train_loader, self.val_loader, self.scheduler = self.accelerator.prepare(
                self.model, self.optimizer, self.train_loader, self.val_loader, self.scheduler
            )
        else:
            self.model, self.optimizer, self.train_loader, self.val_loader = self.accelerator.prepare(
                self.model, self.optimizer, self.train_loader, self.val_loader
            )
        
        # 计算总步数
        self.total_steps = len(self.train_loader) * self.config['training']['num_epochs']
        
        logger.info(f"训练准备完成:")
        logger.info(f"  - 设备: {self.accelerator.device}")
        logger.info(f"  - 进程数: {self.accelerator.num_processes}")
        logger.info(f"  - 混合精度: {self.accelerator.mixed_precision}")
        logger.info(f"  - 每轮步数: {len(self.train_loader)}")
        logger.info(f"  - 总步数: {self.total_steps}")
        
        # 调试：检查可训练参数
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"  - 可训练参数: {trainable_params:,}")
        logger.info(f"  - 总参数: {total_params:,}")
        logger.info(f"  - 可训练比例: {trainable_params/total_params:.2%}")
        
        # 添加调度器调试信息
        if self.scheduler is not None:
            lr_config = self.config['training']['lr_scheduler']
            warmup_steps = lr_config['warmup_epochs'] * len(self.train_loader)
            logger.info(f"学习率调度器调试信息:")
            logger.info(f"  - 调度器类型: {type(self.scheduler).__name__}")
            logger.info(f"  - 基础学习率: {self.config['training']['learning_rate']}")
            logger.info(f"  - 预热步数: {warmup_steps}")
            logger.info(f"  - 总步数: {self.total_steps}")
            logger.info(f"  - 最小学习率: {lr_config['min_lr']}")
            logger.info(f"  - 当前学习率: {self.optimizer.param_groups[0]['lr']}")
    
    def _resume_training(self, resume_from: Optional[str] = None):
        """断点续训练"""
        checkpoint_dir = Path(self.config['checkpoint']['save_dir'])
        
        if resume_from:
            checkpoint_path = Path(resume_from)
        else:
            return
        
        if checkpoint_path.exists():
            logger.info(f"从检查点恢复训练: {checkpoint_path}")
            # 如果模型是用 torch.compile 编译后的 wrapper，accelerator.load_state
            # 在某些环境下可能无法正确序列化/反序列化。为稳健起见，
            # 如果启用了 model 编译，优先加载我们保存的 state_dict / optimizer / scheduler 文件。
            try:
                # 首选加载 training_state.json
                state_file = checkpoint_path / "training_state.json"
                if state_file.exists():
                    import json
                    with open(state_file, 'r') as f:
                        state_info = json.load(f)

                    # 恢复状态
                    self.state.epoch = state_info.get('epoch', 0)
                    self.state.step = state_info.get('step', 0)
                    self.state.best_pair_acc = state_info.get('best_pair_acc', 0.0)
                    self.state.best_epoch = state_info.get('best_epoch', 0)
                else:
                    logger.warning("未找到训练状态文件，使用默认值")

                # 如果启用了模型编译，避免使用 accelerator.load_state
                if self.config['system'].get('compile_model', False):
                    # map_location 用于 torch.load，提前定义以避免未定义引用
                    map_location = getattr(self.accelerator, 'device', None)

                    # 加载 model state_dict
                    model_state_file = checkpoint_path / 'model_state.pt'
                    if model_state_file.exists():
                        model_state = torch.load(model_state_file, map_location=map_location)
                        # 先通过 accelerator.unwrap_model 解开包装（只做一次），再检查是否为 torch.compile 包装的模块(_orig_mod)
                        if hasattr(self.accelerator, 'unwrap_model'):
                            unwrapped = self.accelerator.unwrap_model(self.model)
                        else:
                            unwrapped = self.model

                        if hasattr(unwrapped, '_orig_mod'):
                            model_to_load = unwrapped._orig_mod
                        else:
                            model_to_load = unwrapped

                        model_to_load.load_state_dict(model_state)

                    # 加载 optimizer / scheduler 状态（可选）
                    opt_file = checkpoint_path / 'optimizer.pt'
                    if opt_file.exists() and hasattr(self, 'optimizer') and self.optimizer is not None:
                        opt_state = torch.load(opt_file, map_location=map_location)
                        try:
                            self.optimizer.load_state_dict(opt_state)
                        except Exception:
                            logger.warning('无法加载 optimizer 状态，可能与分布式包装器/版本有关')

                    sched_file = checkpoint_path / 'scheduler.pt'
                    if sched_file.exists() and hasattr(self, 'scheduler') and self.scheduler is not None:
                        try:
                            sched_state = torch.load(sched_file, map_location=map_location)
                            self.scheduler.load_state_dict(sched_state)
                        except Exception:
                            logger.warning('无法加载 scheduler 状态')
                else:
                    # 常规路径：让 accelerator 尝试恢复全部状态（会处理模型/优化器等包装）
                    try:
                        self.accelerator.load_state(checkpoint_path)
                    except Exception as e:
                        logger.warning(f"accelerator.load_state 失败: {e}; 回退到手动加载 state_dict 文件")
                        # 回退到手动加载，使用与编译分支相同的 unwrap 逻辑
                        model_state_file = checkpoint_path / 'model_state.pt'
                        if model_state_file.exists():
                            model_state = torch.load(model_state_file, map_location=getattr(self.accelerator, 'device', None))
                            if hasattr(self.accelerator, 'unwrap_model'):
                                unwrapped = self.accelerator.unwrap_model(self.model)
                            else:
                                unwrapped = self.model

                            if hasattr(unwrapped, '_orig_mod'):
                                model_to_load = unwrapped._orig_mod
                            else:
                                model_to_load = unwrapped

                            model_to_load.load_state_dict(model_state)

                logger.info(f"恢复训练: epoch {self.state.epoch}, 最佳 PairAcc: {self.state.best_pair_acc:.2f}%")
            except Exception as e:
                logger.error(f"从检查点恢复时出错: {e}")
        else:
            logger.warning(f"检查点路径不存在: {checkpoint_path}")
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        
        # Anomaly detection disabled for performance (issue fixed with single forward pass)
        
        # 指标记录
        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter()
        pair_acc_meter = AverageMeter()
        
        end = time.time()
        
        logger.info(f"Epoch {epoch}: 开始迭代训练数据加载器 (共 {len(self.train_loader)} 个批次)")
        
        for step, batch in enumerate(self.train_loader):
            data_time.update(time.time() - end)
            if not isinstance(batch, (list, tuple)) or len(batch) < 2:
                raise RuntimeError('Batch format for pairs dataset should be (good, bad, info)')
            if len(batch) == 4:
                good_images, bad_images, infos, defect_masks = batch
            elif len(batch) == 3:
                good_images, bad_images = batch[0], batch[1]
                defect_masks = None
            else:
                raise RuntimeError(
                    'Batch format for pairs dataset should be (good, bad, info) '
                    'or (good, bad, info, defect_masks)'
                )

            with self.accelerator.accumulate(self.model):
                aux_loss = None
                # Concatenate good and bad images to process in single forward pass
                # This avoids batch norm issues with multiple forward passes
                batch_size = good_images.size(0)
 
                combined_images = torch.cat([good_images, bad_images], dim=0)
                combined_out,add_feat = self.model(combined_images,return_additional_features=True)
                
                # Split the results back
                if isinstance(combined_out, tuple):
                    combined_quality_maps, combined_scores = combined_out
                    good_quality_maps = combined_quality_maps[:batch_size]
                    bad_quality_maps = combined_quality_maps[batch_size:]
                    good_scores = combined_scores[:batch_size]
                    bad_scores = combined_scores[batch_size:]
                    # Reconstruct outputs for compatibility
                    good_out = (good_quality_maps, good_scores)
                    bad_out = (bad_quality_maps, bad_scores)
                else:
                    good_out = combined_out[:batch_size]
                    bad_out = combined_out[batch_size:]
                    good_scores = good_out
                    bad_scores = bad_out

                # 使用新的损失函数，支持加权损失的额外参数
                loss_kwargs = {}
                
                # 检查是否需要加权损失的额外参数
                if self.needs_weighted_params:
                    loss_kwargs['good_images'] = good_images
                    loss_kwargs['bad_images'] = bad_images
                    loss_kwargs['feature_vec'] = add_feat['feature_vec']
                    # 如果模型输出包含质量评价图，也传递给损失函数
                    if isinstance(good_out, tuple) and len(good_out) > 1:
                        # 第一个输出是质量评价图，第二个是池化分数
                        loss_kwargs['good_quality_maps'] = good_out[0]
                        loss_kwargs['bad_quality_maps'] = bad_out[0]
                    # 传递缺陷 mask（供 LocalDefectRankingLoss 等使用）
                    if defect_masks is not None:
                        loss_kwargs['defect_masks'] = defect_masks
                # print("now loss_kwargs is: ", loss_kwargs.keys())
                loss = self.loss_function.forward(good_scores, bad_scores, **loss_kwargs)

                self.accelerator.backward(loss)
                if self.config['advanced']['max_grad_norm'] is not None:
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['advanced']['max_grad_norm']
                    )
                self.optimizer.step()
                self.optimizer.zero_grad()
                if self.scheduler is not None:
                    self.scheduler.step()

            # metrics
            with torch.no_grad():
                pair_acc = self.metrics.pair_accuracy(good_scores, bad_scores)
                
                # 记录组合损失的详细信息（如果可用）
                loss_details = {}
                if hasattr(self.loss_function, 'get_loss_details'):
                    loss_details = self.loss_function.get_loss_details()
                    
            losses.update(loss.item(), good_images.size(0))
            pair_acc_meter.update(pair_acc.item() * 100.0, good_images.size(0))
            batch_time.update(time.time() - end)
            end = time.time()

            global_step = epoch * len(self.train_loader) + step
            self.state.step = global_step
            if global_step % self.config['logging']['log_every_n_steps'] == 0:
                if self.accelerator.is_main_process:
                    lr = self.optimizer.param_groups[0]['lr']
                    log_data = {
                        'train/loss': losses.avg,
                        'train/pair_acc': pair_acc_meter.avg,
                        'train/lr': lr,
                        'train/epoch': epoch,
                        'train/step': global_step 
                    }
                    
                    # 添加组合损失的详细信息到日志
                    if loss_details:
                        for key, value in loss_details.items():
                            log_data[f'train/loss_detail/{key}'] = value
                    
                    if self.config['logging']['use_wandb'] or self.config['logging'].get('use_tensorboard', False):
                        self.accelerator.log(log_data, step=global_step)
                        
                    logger.info(
                        f'Epoch: [{epoch}][{step}/{len(self.train_loader)}] '
                        f'Loss: {losses.avg:.4f} '
                        f'LR: {lr:.6f} '
                        f'PairAcc: {pair_acc_meter.avg:.2f}%'
                    )

        return {
            'loss': losses.avg,
            'pair_acc': pair_acc_meter.avg,
        }
    
    def validate(self, epoch: int) -> Dict[str, float]:
        """验证"""
        self.model.eval()
        
        batch_time = AverageMeter()
        losses = AverageMeter()
        pair_acc_meter = AverageMeter()
        
        with torch.no_grad():
            end = time.time()
            for step, batch in enumerate(self.val_loader):
                if not isinstance(batch, (list, tuple)) or len(batch) < 2:
                    raise RuntimeError('Batch format for pairs dataset should be (good, bad, info)')
                good_images = batch[0]
                bad_images = batch[1]
                # Use the same single forward pass approach as training
                batch_size = good_images.size(0) 
                combined_images = torch.cat([good_images, bad_images], dim=0)
                combined_out,add_feat = self.model(combined_images,return_additional_features=True ) 
                
                # Split the results back
                if isinstance(combined_out, tuple):
                    combined_quality_maps, combined_scores = combined_out
                    good_quality_maps = combined_quality_maps[:batch_size]
                    bad_quality_maps = combined_quality_maps[batch_size:]
                    good_scores = combined_scores[:batch_size]
                    bad_scores = combined_scores[batch_size:]
                    # Reconstruct outputs for compatibility
                    good_out = (good_quality_maps, good_scores)
                    bad_out = (bad_quality_maps, bad_scores)
                else:
                    good_out = combined_out[:batch_size]
                    bad_out = combined_out[batch_size:]
                    good_scores = good_out
                    bad_scores = bad_out
                
                # 使用与训练相同的损失函数调用方式
                loss_kwargs = {}
                
                # 检查是否需要加权损失的额外参数
                if self.needs_weighted_params:
                    loss_kwargs['good_images'] = good_images
                    loss_kwargs['bad_images'] = bad_images
                    loss_kwargs['feature_vec'] =  add_feat['feature_vec'] 
                    
                    # 如果模型输出包含质量评价图，也传递给损失函数
                    if isinstance(good_out, tuple) and len(good_out) > 1:
                        # 第一个输出是质量评价图，第二个是池化分数
                        loss_kwargs['good_quality_maps'] = good_out[0]
                        loss_kwargs['bad_quality_maps'] = bad_out[0]
                
                loss = self.loss_function.forward(good_scores, bad_scores, **loss_kwargs)

                pair_acc = self.metrics.pair_accuracy(good_scores, bad_scores)
                
                # 记录组合损失的详细信息（如果可用）
                loss_details = {}
                if hasattr(self.loss_function, 'get_loss_details'):
                    loss_details = self.loss_function.get_loss_details()

                # gather across processes
                loss = self.accelerator.gather(loss.repeat(good_images.size(0)))
                pair_acc = self.accelerator.gather(pair_acc.repeat(good_images.size(0)))

                losses.update(loss.mean().item(), good_images.size(0))
                pair_acc_meter.update((pair_acc.mean().item() * 100.0), good_images.size(0))
                
                batch_time.update(time.time() - end)
                end = time.time()
                
                if step % 100 == 0 and self.accelerator.is_main_process:
                    logger.info(
                        f'Val: [{step}/{len(self.val_loader)}] '
                        f'Loss: {losses.avg:.4f} ' 
                        f'PairAcc: {pair_acc_meter.avg:.2f}%'
                    )


                    good_rawimage=loss_kwargs['good_images'][0].float().detach().cpu()
                    bad_rawimage=loss_kwargs['bad_images'][0].float().detach().cpu()
                    mean = torch.tensor([0.485, 0.456, 0.406]).view( -1, 1, 1).to(good_rawimage.device)
                    std  = torch.tensor([0.229, 0.224, 0.225]).view( -1, 1, 1).to(good_rawimage.device)
                    good_rawimage = (good_rawimage * std + mean).clamp(0, 1)
                    bad_rawimage = (bad_rawimage * std + mean).clamp(0, 1) 
                    good_sample=loss_kwargs['good_quality_maps'][0].float().detach().cpu()
                    bad_sample=loss_kwargs['bad_quality_maps'][0].float().detach().cpu()
                    good_sample = torch.sigmoid(good_sample)
                    bad_sample = torch.sigmoid(bad_sample) 
                    if self.config['logging']['use_wandb'] or self.config['logging'].get('use_tensorboard', False):
                        self.accelerator.log({
                            'val/loss': losses.avg,
                            'val/pair_acc': pair_acc_meter.avg,
                            'val/epoch': epoch,
                            'val/step': self.state.step,
                            "val/good": [wandb.Image(good_sample[idx].unsqueeze(0), caption=f"idx={idx}") for idx in range(good_sample.size(0))],
                            "val/bad": [wandb.Image(bad_sample[idx].unsqueeze(0), caption=f"idx={idx}") for idx in range(bad_sample.size(0))],
                            "val/good_raw": [wandb.Image(good_rawimage) ],
                            "val/bad_raw": [wandb.Image(bad_rawimage)],
                        }, step=self.state.step)
        
        return {
            'val_loss': losses.avg,
            'val_pair_acc': pair_acc_meter.avg,
        }
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """保存检查点"""
        if not self.accelerator.is_main_process:
            return
        
        checkpoint_dir = Path(self.config['checkpoint']['save_dir'])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 使用 accelerator 保存状态
        checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch}"
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        # 尝试使用 accelerator.save_state（兼容未编译模型）
        saved_with_accelerator = False
        try:
            if not self.config['system'].get('compile_model', False):
                self.accelerator.save_state(checkpoint_path)
                saved_with_accelerator = True
        except Exception as e:
            logger.warning(f"accelerator.save_state 失败: {e}; 将使用手动保存 state_dict 的方式保存检查点")

        # 无论是否使用 accelerator 保存，我们都额外保存 model/optimizer/scheduler 的 state_dict，
        # 以便在 torch.compile 情况下安全恢复。
        try:
            # 先解开 accelerator 的包装，再检查是否为 torch.compile 包装的模块(_orig_mod)
            unwrapped = getattr(self.accelerator, 'unwrap_model', lambda m: m)(self.model)
            if hasattr(unwrapped, '_orig_mod'):
                model_to_save = unwrapped._orig_mod
            else:
                model_to_save = unwrapped
            model_state = model_to_save.state_dict()
            torch.save(model_state, checkpoint_path / 'model_state.pt')
            logger.info("模型状态已保存到 model_state.pt")

            if hasattr(self, 'optimizer') and self.optimizer is not None:
                try:
                    torch.save(self.optimizer.state_dict(), checkpoint_path / 'optimizer.pt')
                except Exception:
                    logger.warning('保存 optimizer 状态失败')

            if hasattr(self, 'scheduler') and self.scheduler is not None:
                try:
                    # Some schedulers are not picklable; save state_dict if available
                    if hasattr(self.scheduler, 'state_dict'):
                        torch.save(self.scheduler.state_dict(), checkpoint_path / 'scheduler.pt')
                except Exception:
                    logger.warning('保存 scheduler 状态失败')
        except Exception as e:
            logger.error(f"手动保存 model/optimizer/scheduler 状态时出错: {e}")
        
        # 保存额外的训练状态信息
        state_info = {
            'epoch': epoch,
            'step': self.state.step,
            'best_pair_acc': self.state.best_pair_acc,
            'best_epoch': self.state.best_epoch,
            'config': self.config,
        }
        
        # 保存状态信息到单独文件
        state_file = checkpoint_path / "training_state.json"
        with open(state_file, 'w') as f:
            import json
            json.dump(state_info, f, indent=2)
        
        # 保存最佳模型
        if is_best:
            best_path = checkpoint_dir / "best_model"
            best_path.mkdir(parents=True, exist_ok=True)
            # 尝试使用 accelerator 保存全部状态
            try:
                if not self.config['system'].get('compile_model', False):
                    self.accelerator.save_state(best_path)
            except Exception as e:
                logger.warning(f"accelerator.save_state(best) 失败: {e}")
 
            unwrapped = getattr(self.accelerator, 'unwrap_model', lambda m: m)(self.model)
            if hasattr(unwrapped, '_orig_mod'):
                model_to_save = unwrapped._orig_mod
            else:
                model_to_save = unwrapped
            torch.save(model_to_save.state_dict(), best_path / 'model_state.pt')
            if hasattr(self, 'optimizer') and self.optimizer is not None:
                torch.save(self.optimizer.state_dict(), best_path / 'optimizer.pt')
            if hasattr(self, 'scheduler') and self.scheduler is not None and hasattr(self.scheduler, 'state_dict'):
                torch.save(self.scheduler.state_dict(), best_path / 'scheduler.pt') 

            # 也保存最佳模型的状态信息
            best_state_file = best_path / "training_state.json"
            with open(best_state_file, 'w') as f:
                json.dump(state_info, f, indent=2)
            
        # 清理旧检查点
        keep_last_n = self.config['checkpoint']['keep_last_n']
        if keep_last_n > 0:
            checkpoints = sorted([d for d in checkpoint_dir.iterdir() 
                                if d.is_dir() and d.name.startswith("checkpoint_epoch_")])
            if len(checkpoints) > keep_last_n:
                for checkpoint in checkpoints[:-keep_last_n]:
                    import shutil
                    shutil.rmtree(checkpoint)
        
        logger.info(f"检查点已保存: {checkpoint_path}")
    
    def train(self):
        """主训练循环"""
        logger.info("开始训练...")
        
        start_epoch = self.state.epoch
        num_epochs = self.config['training']['num_epochs']
        
        logger.info(f"训练配置: 起始epoch={start_epoch}, 总epoch数={num_epochs}")
        logger.info(f"训练数据加载器长度: {len(self.train_loader)}")
        
        for epoch in range(start_epoch, num_epochs):
            logger.info(f"开始训练 epoch {epoch}/{num_epochs}")
            # 训练一个epoch
            try:
                train_metrics = self.train_epoch(epoch)
                logger.info(f"Epoch {epoch} 训练完成: {train_metrics}")
            except Exception as e:
                logger.error(f"Epoch {epoch} 训练失败: {e}", exc_info=True)
                raise
            
            # 验证
            val_metrics = {}
            if (epoch % self.config['validation']['eval_every_n_epochs'] == 0 or 
                epoch == num_epochs - 1):
                val_metrics = self.validate(epoch)
                
                # 检查是否是最佳模型
                is_best = False
                current_pair_acc = val_metrics.get('val_pair_acc', 0.0)
                if current_pair_acc > self.state.best_pair_acc:
                    self.state.best_pair_acc = current_pair_acc
                    self.state.best_epoch = epoch
                    is_best = True
                
                if self.accelerator.is_main_process:
                    logger.info(
                        f'Epoch [{epoch}/{num_epochs}] '
                        f'Val Loss: {val_metrics["val_loss"]:.4f} '
                        f'Val PairAcc: {val_metrics["val_pair_acc"]:.2f}% '
                        f'Best PairAcc: {self.state.best_pair_acc:.2f}%'
                    )
                    
                    # 记录到 wandb/TensorBoard - 增强验证指标记录
                    if self.config['logging']['use_wandb'] or self.config['logging'].get('use_tensorboard', False):
                        # 合并训练和验证指标
                        log_data = {**train_metrics}
                        
                        # 验证指标
                        log_data.update({
                            'validation/loss': val_metrics['val_loss'],
                            'validation/pair_acc': val_metrics['val_pair_acc'],
                        })
                        
                        # 最佳指标记录
                        log_data.update({
                            'best/pair_acc': self.state.best_pair_acc,
                            'best/epoch': self.state.best_epoch,
                        })
                        
                        # 添加当前学习率
                        if hasattr(self, 'optimizer'):
                            log_data['training/learning_rate'] = self.optimizer.param_groups[0]['lr']
                        
                        # 添加epoch信息
                        log_data['epoch'] = epoch
                        log_data['progress'] = epoch / num_epochs
                        
                        self.accelerator.log(log_data, step=epoch)
                        
                        # 单独记录验证指标（使用global step便于对比训练过程）
                        val_step = epoch * len(self.train_loader)
                        val_log_data = {
                            'val_pair_acc_step': val_metrics['val_pair_acc'],
                            'val_loss_step': val_metrics['val_loss'],
                        }
                        self.accelerator.log(val_log_data, step=val_step)
            else:
                # 即使不是验证epoch，也记录训练指标到wandb
                if self.accelerator.is_main_process and (self.config['logging']['use_wandb'] or self.config['logging'].get('use_tensorboard', False)):
                    log_data = {**train_metrics}
                    log_data['epoch'] = epoch
                    log_data['progress'] = epoch / num_epochs
                    if hasattr(self, 'optimizer'):
                        log_data['training/learning_rate'] = self.optimizer.param_groups[0]['lr']
                    self.accelerator.log(log_data, step=epoch)
            
            # 保存检查点
            if epoch % self.config['checkpoint']['save_every_n_epochs'] == 0 or epoch == num_epochs - 1:
                self.save_checkpoint(epoch, is_best)
            
            self.state.epoch = epoch + 1
        
        logger.info("训练完成!")
        logger.info(f"最佳验证 PairAcc: {self.state.best_pair_acc:.2f}% (Epoch {self.state.best_epoch})")
        
        # 结束所有 trackers
        if self.accelerator.is_main_process and (self.config['logging']['use_wandb'] or self.config['logging'].get('use_tensorboard', False)):
            self.accelerator.end_training()
     

def main():
    parser = argparse.ArgumentParser(description='IQA Training')
    parser.add_argument('--config', type=str, default='train/config/ablation_attention_worstk/ablation_attention_plus_worstk_randompool_sc_varlossch16_localdefect.yaml',
                        help='训练配置文件路径')
    parser.add_argument('--resume', type=str, default=None,
                        help='断点续训练路径')
    
    args = parser.parse_args()
    
    # 创建训练器并开始训练
    trainer = IQATrainer(args.config, args.resume)
    trainer.train()

if __name__ == '__main__':
    main() 
