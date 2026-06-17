"""
Image preprocessing transforms for IQA training.
Extracted from pre_trainer.py for better organization.
"""

import random
import torch
import numpy as np
import logging
from PIL import Image
import torchvision.transforms as transforms
import torchvision.transforms as T
from torchvision.transforms.functional import resize as tv_resize


class SafeColorJitter(transforms.ColorJitter):
    """
    安全的 ColorJitter，避免 hue 调整时的 uint8 溢出问题
    """
    def __init__(self, brightness=0, contrast=0, saturation=0, hue=0):
        # 限制 hue 参数到更安全的范围
        if hue > 0.05:
            import logging
            logging.warning(f"Hue value {hue} is large, clipping to 0.05 to avoid overflow")
            hue = 0.05
        super().__init__(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue)
    
    def forward(self, img):
        try:
            return super().forward(img)
        except OverflowError as e:
            import logging
            logging.warning(f"ColorJitter overflow error: {e}, returning original image")
            return img


class CenterSquareCrop:
    """Center-crop a square region using the shortest side, then let later Resize scale it."""
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        right = left + side
        bottom = top + side
        box = (left, top, right, bottom)
        # If a shared_state ref is attached and recording requested, write the crop box
        try:
            if hasattr(self, '_shared_state_ref') and getattr(self, '_record_crops', False):
                phase = self._shared_state_ref.get('current_phase', 'pre')
                key = 'pre_crop_boxes' if phase == 'pre' else 'post_crop_boxes'
                self._shared_state_ref.setdefault(key, []).append(box)
        except Exception:
            logging.exception("Failed to record CenterSquareCrop box")

        return img.crop(box)


class RandomSafeCenterSquareCrop:
    """
    Randomized center-ish square crop with safety:
    - If min(w,h) < crop_size, first upsample so min side == crop_size
    - Then sample a crop center with small jitter around the image center, ensuring valid crop
    """
    def __init__(self, crop_size: int, jitter_ratio: float = 0.2):
        self.crop_size = int(crop_size)
        self.jitter_ratio = float(max(0.0, min(0.5, jitter_ratio)))

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        side = min(w, h)
        if side < self.crop_size:
            scale = self.crop_size / float(side)
            new_w, new_h = int(round(w * scale)), int(round(h * scale))
            img = tv_resize(img, [new_h, new_w])
            w, h = img.size

        # Compute allowed top-left ranges
        max_x = max(0, w - self.crop_size)
        max_y = max(0, h - self.crop_size)

        # Jitter around center
        cx_nominal = (w - self.crop_size) / 2.0
        cy_nominal = (h - self.crop_size) / 2.0
        jitter_x = self.jitter_ratio * max_x
        jitter_y = self.jitter_ratio * max_y
        left_min = max(0.0, cx_nominal - jitter_x)
        left_max = min(float(max_x), cx_nominal + jitter_x)
        top_min = max(0.0, cy_nominal - jitter_y)
        top_max = min(float(max_y), cy_nominal + jitter_y)

        # If jitter window degenerates (e.g., max_x==0), just use nominal center
        left = cx_nominal if left_max <= left_min else random.uniform(left_min, left_max)
        top = cy_nominal if top_max <= top_min else random.uniform(top_min, top_max)

        left = int(round(left))
        top = int(round(top))
        right = left + self.crop_size
        bottom = top + self.crop_size
        box = (left, top, right, bottom)

        # Record crop box into shared state if requested
        try:
            if hasattr(self, '_shared_state_ref') and getattr(self, '_record_crops', False):
                phase = self._shared_state_ref.get('current_phase', 'pre')
                key = 'pre_crop_boxes' if phase == 'pre' else 'post_crop_boxes'
                self._shared_state_ref.setdefault(key, []).append(box)
        except Exception:
            logging.exception("Failed to record RandomSafeCenterSquareCrop box")

        return img.crop(box)


class SynchronizedTransforms:
    """
    同步变换类，确保好图和坏图使用相同的随机参数
    解决IQA训练中区域不对应的问题
    """
    def __init__(self, transform_list, shared_state=None):
        self.transform_list = transform_list
        # shared_state 用于在一对调用（好图/坏图）之间共享同一份随机状态
        # 结构: { 'state': Optional[dict], 'use_count': int }
        self._shared_state = shared_state if shared_state is not None else {'state': None, 'use_count': 0}

    def __call__(self, img):
        # 逻辑：
        # 第一次调用：捕获当前(pre)状态 → 设置到pre → 执行 → 捕获(post) → 将全局状态设为post（推进随机性）
        # 第二次调用：设置到同一个pre → 执行 → 将全局状态设为post → 清空共享状态

        # 初始化共享容器结构
        # Ensure expected keys exist
        if 'pre' not in self._shared_state:
            self._shared_state['pre'] = None
            self._shared_state['post'] = None
            self._shared_state['use_count'] = 0
        # Optional flags for crop logging
        self._shared_state.setdefault('enable_crop_logging', False)

        if self._shared_state['pre'] is None:
            # 第一张（好/坏中的任意一个）：记录pre
            pre_state = {
                'random': random.getstate(),
                'torch': torch.get_rng_state(),
                'numpy': np.random.get_state(),
            }
            self._shared_state['pre'] = pre_state

            # 使用pre状态执行
            random.setstate(pre_state['random'])
            torch.set_rng_state(pre_state['torch'])
            np.random.set_state(pre_state['numpy'])

            # If crop logging enabled, mark transforms so they can record crop boxes
            if self._shared_state.get('enable_crop_logging', False):
                # set phase marker
                self._shared_state['current_phase'] = 'pre'
                for transform in self.transform_list:
                    try:
                        setattr(transform, '_shared_state_ref', self._shared_state)
                        setattr(transform, '_record_crops', True)
                    except Exception:
                        pass

            for transform in self.transform_list:
                img = transform(img)

            # 记录post并前推全局随机状态
            post_state = {
                'random': random.getstate(),
                'torch': torch.get_rng_state(),
                'numpy': np.random.get_state(),
            }
            self._shared_state['post'] = post_state
            random.setstate(post_state['random'])
            torch.set_rng_state(post_state['torch'])
            np.random.set_state(post_state['numpy'])

            self._shared_state['use_count'] = 1

            # clear transform markers after first run
            if self._shared_state.get('enable_crop_logging', False):
                for transform in self.transform_list:
                    try:
                        setattr(transform, '_record_crops', False)
                        # keep _shared_state_ref for potential debugging
                    except Exception:
                        pass

            return img
        else:
            # 第二张：复用同一个pre，执行后推进到相同的post
            pre_state = self._shared_state['pre']
            post_state = self._shared_state['post']

            random.setstate(pre_state['random'])
            torch.set_rng_state(pre_state['torch'])
            np.random.set_state(pre_state['numpy'])

            # If crop logging enabled, set phase marker for post
            if self._shared_state.get('enable_crop_logging', False):
                self._shared_state['current_phase'] = 'post'
                for transform in self.transform_list:
                    try:
                        setattr(transform, '_shared_state_ref', self._shared_state)
                        setattr(transform, '_record_crops', True)
                    except Exception:
                        pass

            for transform in self.transform_list:
                img = transform(img)

            random.setstate(post_state['random'])
            torch.set_rng_state(post_state['torch'])
            np.random.set_state(post_state['numpy'])

            # If logging enabled, compare recorded crop boxes and log
            if self._shared_state.get('enable_crop_logging', False):
                pre_boxes = self._shared_state.get('pre_crop_boxes', [])
                post_boxes = self._shared_state.get('post_crop_boxes', [])
                logger = logging.getLogger(__name__)
                logger.info('Pre crop boxes: %s', pre_boxes)
                logger.info('Post crop boxes: %s', post_boxes)

                # Compare lengths and individual boxes
                if len(pre_boxes) != len(post_boxes):
                    logger.warning('Mismatch in number of crop boxes: pre=%d post=%d', len(pre_boxes), len(post_boxes))
                else:
                    for i, (a, b) in enumerate(zip(pre_boxes, post_boxes)):
                        if a != b:
                            logger.warning('Crop box #%d differs: pre=%s post=%s', i, a, b)
                        else:
                            logger.info('Crop box #%d matches: %s', i, a)

                # cleanup crop records for next pair
                self._shared_state.pop('pre_crop_boxes', None)
                self._shared_state.pop('post_crop_boxes', None)
                self._shared_state.pop('current_phase', None)

            # 清理并准备下一对
            self._shared_state['use_count'] = 0
            self._shared_state['pre'] = None
            self._shared_state['post'] = None
            return img

    def snapshot_shared_state(self) -> dict:
        """
        Return a deep copy of the current _shared_state so it can be restored later
        (e.g. to re-apply identical geometric ops to a defect mask).
        Must be called after both members of a pair have been processed, when
        the state has been cleared to pre=None/post=None.
        """
        import copy
        return copy.deepcopy(self._shared_state)

    def restore_shared_state(self, snapshot: dict) -> None:
        """Restore a previously snapshotted _shared_state."""
        import copy
        self._shared_state.clear()
        self._shared_state.update(copy.deepcopy(snapshot))


def create_synchronized_transforms(good_transforms, bad_transforms, log_crops: bool = False):
    """
    创建同步变换，确保好图和坏图使用相同的随机参数
    
    Args:
        good_transforms: 好图的变换列表
        bad_transforms: 坏图的变换列表
    
    Returns:
        (synchronized_good, synchronized_bad): 两个同步变换对象
    """
    # 为好/坏图像构建共享的随机状态容器，确保同一对调用共享随机参数
    shared_state = {'state': None, 'use_count': 0, 'enable_crop_logging': bool(log_crops)}
    sync_good = SynchronizedTransforms(good_transforms, shared_state)
    sync_bad = SynchronizedTransforms(bad_transforms, shared_state)
    
    return sync_good, sync_bad


def get_interpolation_mode(interpolation_name: str):
    """获取插值方法"""
    interp_map = {
        'bilinear': transforms.InterpolationMode.BILINEAR,
        'bicubic': transforms.InterpolationMode.BICUBIC,
        'nearest': transforms.InterpolationMode.NEAREST,
    }
    return interp_map.get(interpolation_name, transforms.InterpolationMode.BILINEAR)


def create_train_transforms(img_size: int, interpolation: str = "bilinear", 
                          use_random_crop: bool = True, jitter_ratio: float = 0.2):
    """
    创建训练数据变换（先裁剪后缩放，确保区域一致）
    
    Args:
        img_size: 目标图像尺寸
        interpolation: 插值方法
        use_random_crop: 是否使用随机裁剪
        jitter_ratio: 随机裁剪的抖动比例
    
    Returns:
        transforms.Compose: 训练变换
    """
    transforms_list = []
    
    # 先裁剪，再缩放到目标尺寸
    if use_random_crop:
        transforms_list.append(RandomSafeCenterSquareCrop(img_size, jitter_ratio))
    else:
        transforms_list.append(CenterSquareCrop())
    
    transforms_list.append(transforms.Resize(img_size, interpolation=get_interpolation_mode(interpolation)))
    
    # 水平翻转
    transforms_list.append(transforms.RandomHorizontalFlip())
    
    # 转换为tensor和归一化
    transforms_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return transforms.Compose(transforms_list)


def create_val_transforms(img_size: int, interpolation: str = "bilinear"):
    """
    创建验证数据变换（先裁剪后缩放，确定性）
    
    Args:
        img_size: 目标图像尺寸
        interpolation: 插值方法
    
    Returns:
        transforms.Compose: 验证变换
    """
    transforms_list = [ 
        transforms.Resize(img_size, interpolation=get_interpolation_mode(interpolation)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]
    return transforms.Compose(transforms_list)


# --------------------------------------------------------------------------------------
# Backward Compatibility Wrapper
# Some older scripts (e.g., val.py) attempt to import `create_transforms` expecting
# a unified factory that returns either train or val transforms depending on split.
# We provide a lightweight wrapper here to avoid ImportError while preserving
# the newer explicit API (create_train_transforms/create_val_transforms).
# --------------------------------------------------------------------------------------
def create_transforms(aug_config: dict, split: str = 'train', image_size: int = 448):
    """Backward-compatible unified transform factory.

    Args:
        aug_config (dict): Augmentation section from config. Expected optional keys:
            - image_size (int)
            - interpolation (str)
            - train_aug (dict): may contain 'jitter_ratio', 'use_random_crop'
        split (str): 'train' or 'val'
        image_size (int): Fallback image size if not in aug_config.

    Returns:
        torchvision.transforms.Compose: The composed transforms.
    """
    if aug_config is None:
        aug_config = {}

    # Allow function arg to override config
    img_size = aug_config.get('image_size', image_size)
    interpolation = aug_config.get('interpolation', 'bilinear')

    if split == 'train':
        train_aug = aug_config.get('train_aug', {}) or {}
        jitter_ratio = train_aug.get('jitter_ratio', 0.2)
        use_random_crop = train_aug.get('use_random_crop', True)
        return create_train_transforms(
            img_size=img_size,
            interpolation=interpolation,
            use_random_crop=use_random_crop,
            jitter_ratio=jitter_ratio,
        )
    else:
        return create_val_transforms(
            img_size=img_size,
            interpolation=interpolation,
        )


# --------------------------------------------------------------------------------------
# Mask transform helpers — mirror geometric ops for binary/numpy masks
# --------------------------------------------------------------------------------------

class MaskRandomSafeSquareCrop:
    """
    Mirror RandomSafeCenterSquareCrop for numpy masks [C, H, W].
    Same upsample-then-crop logic ensures pixel-perfect alignment.
    """
    def __init__(self, crop_size: int, jitter_ratio: float):
        self.crop_size = int(crop_size)
        self.jitter_ratio = float(max(0.0, min(0.5, jitter_ratio)))

    def __call__(self, mask: np.ndarray) -> np.ndarray:
        H, W = mask.shape[-2:]
        side = min(H, W)

        # Exactly mirrors RandomSafeCenterSquareCrop: upsample if image is too small
        if side < self.crop_size:
            scale = self.crop_size / float(side)
            new_W = int(round(W * scale))
            new_H = int(round(H * scale))
            # Upsample each channel with nearest-neighbor
            upsampled = []
            for c in range(mask.shape[0] if mask.ndim == 3 else 1):
                ch = mask[c] if mask.ndim == 3 else mask
                ch_u8 = (ch * 255).astype(np.uint8) if ch.dtype != np.uint8 else ch
                from PIL import Image
                img = Image.fromarray(ch_u8, mode='L')
                img_resized = img.resize((new_W, new_H), resample=Image.NEAREST)
                upsampled.append(np.array(img_resized).astype(np.float32) / 255.0)
            mask = np.stack(upsampled, axis=0) if mask.ndim == 3 else upsampled[0]
            H, W = mask.shape[-2:]
            side = min(H, W)

        max_x = max(0, W - self.crop_size)
        max_y = max(0, H - self.crop_size)
        cx_nominal = (W - self.crop_size) / 2.0
        cy_nominal = (H - self.crop_size) / 2.0
        jitter_x = self.jitter_ratio * max_x
        jitter_y = self.jitter_ratio * max_y
        left_min = max(0.0, cx_nominal - jitter_x)
        left_max = min(float(max_x), cx_nominal + jitter_x)
        top_min = max(0.0, cy_nominal - jitter_y)
        top_max = min(float(max_y), cy_nominal + jitter_y)
        left = cx_nominal if left_max <= left_min else random.uniform(left_min, left_max)
        top = cy_nominal if top_max <= top_min else random.uniform(top_min, top_max)
        left = int(round(left))
        top = int(round(top))
        result = mask[..., top:top + self.crop_size, left:left + self.crop_size]
        # Ensure consistent [0, 1] float32 output regardless of input dtype.
        # uint8 [0, 255] → float32 [0, 1]; float already [0, 1] → unchanged.
        if result.dtype == np.uint8:
            result = result.astype(np.float32) / 255.0
        elif result.dtype != np.float32:
            result = result.astype(np.float32)
        return result


class MaskCenterSquareCrop:
    """Mirror CenterSquareCrop for numpy masks [C, H, W]."""
    def __call__(self, mask: np.ndarray) -> np.ndarray:
        H, W = mask.shape[-2:]
        top = (H - min(H, W)) // 2
        left = (W - min(H, W)) // 2
        crop_size = min(H, W)
        return mask[..., top:top + crop_size, left:left + crop_size]


class MaskResize:
    """
    Mirror torchvision Resize for numpy masks [C, H, W] using nearest-neighbor
    to preserve binary values.
    """
    def __init__(self, size, interpolation=None):
        self.size = (size, size) if isinstance(size, int) else tuple(size)

    def __call__(self, mask: np.ndarray) -> np.ndarray:
        from PIL import Image
        C = mask.shape[0] if mask.ndim == 3 else 1
        results = []
        for c in range(C):
            ch = mask[c] if mask.ndim == 3 else mask
            ch_u8 = (ch * 255).astype(np.uint8) if ch.dtype != np.uint8 else ch
            img = Image.fromarray(ch_u8, mode='L')
            resized = img.resize(self.size, resample=Image.NEAREST)
            # Convert back to float32 [0, 1] so the value domain stays consistent
            results.append(np.array(resized).astype(np.float32) / 255.0)
        return np.stack(results, axis=0)


class MaskRandomHorizontalFlip:
    """Mirror torchvision RandomHorizontalFlip for numpy masks."""
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, mask: np.ndarray) -> np.ndarray:
        if random.random() < self.p:
            return np.flip(mask, axis=-1).copy()
        return mask


def build_mask_transforms(image_transform_list) -> list:
    """
    Build a mask transform list that mirrors the geometric ops
    (RandomSafeCenterSquareCrop, CenterSquareCrop, Resize, RandomHorizontalFlip)
    from an image transform list.  ToTensor / Normalize are skipped.
    """
    mask_tfms = []
    for tfm in image_transform_list:
        if isinstance(tfm, RandomSafeCenterSquareCrop):
            mask_tfms.append(MaskRandomSafeSquareCrop(tfm.crop_size, tfm.jitter_ratio))
        elif isinstance(tfm, CenterSquareCrop):
            mask_tfms.append(MaskCenterSquareCrop())
        elif isinstance(tfm, T.Resize):
            interp = getattr(tfm, 'interpolation', None)
            mask_tfms.append(MaskResize(tfm.size, interpolation=interp))
        elif isinstance(tfm, T.RandomHorizontalFlip):
            mask_tfms.append(MaskRandomHorizontalFlip(p=tfm.p))
    return mask_tfms


def transform_mask_with_sync(mask: np.ndarray, sync_bad, snap: dict = None):
    """
    Transform a raw numpy defect mask using the SAME geometric ops as sync_bad,
    then return as a torch.Tensor [1, H, W] (float32 0/1).

    Args:
        mask: numpy array [H, W] or [1, H, W], values in [0, 1] range
        sync_bad: SynchronizedTransforms instance used for bad_img
        snap: optional pre-existing shared_state snapshot (from sync_bad.snapshot_shared_state()).
              If None, snapshots inside.

    Returns:
        torch.Tensor [1, H', W'] float32 0/1, or None if mask is None
    """
    if mask is None:
        return None
    if snap is None:
        snap = sync_bad.snapshot_shared_state()

    # Build mask-only transforms (geometric ops only, no ToTensor/Normalize)
    mask_tfms = build_mask_transforms(sync_bad.transform_list)
    # _shared_state must be a dict; use None so it gets initialized to the default {'state': None, 'use_count': 0}
    sync_mask = SynchronizedTransforms(mask_tfms, None)
    sync_mask.restore_shared_state(snap)

    if mask.ndim == 2:
        mask = mask[np.newaxis, ...]  # [1, H, W]
    mask_np = mask.astype(np.float32)
    result = sync_mask(mask_np)
    if not isinstance(result, torch.Tensor):
        result = torch.from_numpy(np.array(result)).float()
    return result


