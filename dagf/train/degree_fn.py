from typing import Optional, Callable, Tuple
from PIL import Image, ImageFilter, ImageEnhance
import random
import io
import numpy as np
from scipy.ndimage import rotate, convolve

# 1. 高斯模糊降质（固定半径）
def gaussian_blur(radius: float = 2.0) -> Callable[[Image.Image], Image.Image]:
    def _blur(img: Image.Image) -> Image.Image:
        return img.filter(ImageFilter.GaussianBlur(radius=radius))
    return _blur

# 2. 随机高斯模糊（在指定范围内随机选择模糊强度）
def random_gaussian_blur(min_radius: float = 0.5, max_radius: float = 3.0) -> Callable[[Image.Image], Image.Image]:
    def _blur(img: Image.Image) -> Image.Image:
        radius = random.uniform(min_radius, max_radius)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))
    return _blur

# 3. 偏色（Color shift）降质：调整色相/饱和度（通过饱和度模拟偏色）
def color_shift(saturation_factor: float = 0.5) -> Callable[[Image.Image], Image.Image]:
    def _shift(img: Image.Image) -> Image.Image:
        enhancer = ImageEnhance.Color(img)
        return enhancer.enhance(saturation_factor)  # <1.0 偏灰，>1.0 更鲜艳
    return _shift

# 4. 随机偏色（在合理范围内随机调整饱和度）
def random_color_shift(min_factor: float = 0.3, max_factor: float = 1.2) -> Callable[[Image.Image], Image.Image]:
    def _shift(img: Image.Image) -> Image.Image:
        factor = random.uniform(min_factor, max_factor)
        enhancer = ImageEnhance.Color(img)
        return enhancer.enhance(factor)
    return _shift

# 5. 组合降质：同时加模糊和偏色
def combined_degrade(
    blur_radius: float = 1.5,
    saturation_factor: float = 0.6
) -> Callable[[Image.Image], Image.Image]:
    def _degrade(img: Image.Image) -> Image.Image:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        enhancer = ImageEnhance.Color(img)
        return enhancer.enhance(saturation_factor)
    return _degrade

# 6. 无操作（用于 Optional 场景，表示“不降质”）
def identity() -> Callable[[Image.Image], Image.Image]:
    return lambda img: img

# 7. 马赛克降质
def mosaic(size: int = 10) -> Callable[[Image.Image], Image.Image]:
    def _mosaic(img: Image.Image) -> Image.Image:
        w, h = img.size
        if size <= 1: return img
        img_small = img.resize((max(1, w // size), max(1, h // size)), resample=Image.NEAREST)
        return img_small.resize((w, h), resample=Image.NEAREST)
    return _mosaic

def random_mosaic(min_size: int = 5, max_size: int = 20) -> Callable[[Image.Image], Image.Image]:
    def _mosaic(img: Image.Image) -> Image.Image:
        size = random.randint(min_size, max_size)
        return mosaic(size=size)(img)
    return _mosaic

# 8. MPEG (JPEG) 压缩降质
def mpeg_compression(quality: int = 10) -> Callable[[Image.Image], Image.Image]:
    def _compress(img: Image.Image) -> Image.Image:
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer)
    return _compress

def random_mpeg_compression(min_quality: int = 5, max_quality: int = 30) -> Callable[[Image.Image], Image.Image]:
    def _compress(img: Image.Image) -> Image.Image:
        quality = random.randint(min_quality, max_quality)
        return mpeg_compression(quality=quality)(img)
    return _compress

# 9. 椒盐噪声
def salt_and_pepper_noise(prob: float = 0.02) -> Callable[[Image.Image], Image.Image]:
    def _noise(img: Image.Image) -> Image.Image:
        img_np = np.array(img)
        mask = np.random.rand(*img_np.shape[:2])
        img_np[mask < prob / 2] = 0    # Pepper
        img_np[mask > 1 - prob / 2] = 255 # Salt
        return Image.fromarray(img_np)
    return _noise

def random_salt_and_pepper_noise(min_prob: float = 0.01, max_prob: float = 0.05) -> Callable[[Image.Image], Image.Image]:
    def _noise(img: Image.Image) -> Image.Image:
        prob = random.uniform(min_prob, max_prob)
        return salt_and_pepper_noise(prob=prob)(img)
    return _noise

# 10. 运动模糊
def motion_blur(radius: int = 5, angle: float = 0) -> Callable[[Image.Image], Image.Image]:
    def _blur(img: Image.Image) -> Image.Image:
        # Create motion blur kernel
        kernel = np.zeros((radius, radius))
        kernel[int((radius - 1) / 2), :] = np.ones(radius)
        kernel = rotate(kernel, angle, reshape=False)
        kernel = kernel / np.sum(kernel)
        
        img_np = np.array(img)
        if len(img_np.shape) == 3:
            channels = []
            for i in range(3):
                channels.append(convolve(img_np[:, :, i], kernel))
            img_np = np.stack(channels, axis=2)
        else:
            img_np = convolve(img_np, kernel)
        return Image.fromarray(img_np.astype(np.uint8))
    return _blur

def random_motion_blur(min_radius: int = 3, max_radius: int = 15, min_angle: float = 0, max_angle: float = 360) -> Callable[[Image.Image], Image.Image]:
    def _blur(img: Image.Image) -> Image.Image:
        radius = random.randint(min_radius, max_radius)
        angle = random.uniform(min_angle, max_angle)
        return motion_blur(radius=radius, angle=angle)(img)
    return _blur

# 11. 局部降质包装器
# degrade_fn 返回被局部降质的图片（不改签名，保持兼容）
# 返回 (img, mask) 元组：mask 是 [0,1] 的 numpy 二值数组（1=缺陷区域），与原图尺寸相同
def random_local_degrade(degrade_fn: Callable[[Image.Image], Image.Image], min_ratio: float = 0.1, max_ratio: float = 0.5) -> Callable[[Image.Image], Tuple[Image.Image, np.ndarray]]:
    def _local(img: Image.Image) -> Tuple[Image.Image, np.ndarray]:
        w, h = img.size
        rw = int(w * random.uniform(min_ratio, max_ratio))
        rh = int(h * random.uniform(min_ratio, max_ratio))
        rx = random.randint(0, w - rw)
        ry = random.randint(0, h - rh)

        # Build binary mask: 1 inside defect region, 0 elsewhere
        mask = np.zeros((h, w), dtype=np.float32)
        mask[ry:ry + rh, rx:rx + rw] = 1.0

        region = img.crop((rx, ry, rx + rw, ry + rh))
        degraded_region = degrade_fn(region)

        img_copy = img.copy()
        img_copy.paste(degraded_region, (rx, ry))
        return img_copy, mask
    return _local


