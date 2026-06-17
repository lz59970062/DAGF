from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _to_rgb_float(image: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
    if image.dtype != np.float32:
        image = image.astype(np.float32)
    if image.max() > 1.0:
        image = image / 255.0
    return np.clip(image, 0.0, 1.0)


def psnr(reference: np.ndarray, enhanced: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(reference, enhanced, data_range=1.0))


def ssim(reference: np.ndarray, enhanced: np.ndarray) -> float:
    return float(structural_similarity(reference, enhanced, channel_axis=2, data_range=1.0))


def uciqe(image: np.ndarray) -> float:
    rgb = (_to_rgb_float(image) * 255).astype(np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.sqrt((a - 128.0) ** 2 + (b - 128.0) ** 2)
    saturation = chroma / np.sqrt(chroma**2 + l**2 + 1e-8)
    return float(0.4680 * chroma.std() + 0.2745 * np.percentile(l, 99) - 0.2576 * np.percentile(l, 1) + 0.2576 * saturation.mean())


def _eme(channel: np.ndarray, block_size: int = 8) -> float:
    h, w = channel.shape
    score = 0.0
    count = 0
    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            patch = channel[y : y + block_size, x : x + block_size]
            if patch.size == 0:
                continue
            min_v = float(patch.min()) + 1e-6
            max_v = float(patch.max()) + 1e-6
            score += 20.0 * np.log10(max_v / min_v)
            count += 1
    return score / max(count, 1)


def uiqm(image: np.ndarray) -> float:
    rgb = _to_rgb_float(image)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    uicm = -0.0268 * np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.1586 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    gray = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    uism = _eme(gray)
    hsv = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    uiconm = float(hsv[..., 2].std() / 255.0)
    return float(0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm)


def niqe(image: np.ndarray) -> Optional[float]:
    try:
        from skimage.metrics import niqe as skimage_niqe
    except Exception:
        return None
    gray = cv2.cvtColor((_to_rgb_float(image) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return float(skimage_niqe(gray))


def evaluate_image_pair(
    enhanced: str | Path | Image.Image | np.ndarray,
    reference: str | Path | Image.Image | np.ndarray | None = None,
) -> Dict[str, float]:
    enhanced_arr = _to_rgb_float(enhanced)
    metrics: Dict[str, float] = {
        "UCIQE": uciqe(enhanced_arr),
        "UIQM": uiqm(enhanced_arr),
    }
    niqe_value = niqe(enhanced_arr)
    if niqe_value is not None:
        metrics["NIQE"] = niqe_value
    if reference is not None:
        reference_arr = _to_rgb_float(reference)
        if reference_arr.shape != enhanced_arr.shape:
            reference_arr = cv2.resize(reference_arr, (enhanced_arr.shape[1], enhanced_arr.shape[0]), interpolation=cv2.INTER_AREA)
        metrics["PSNR"] = psnr(reference_arr, enhanced_arr)
        metrics["SSIM"] = ssim(reference_arr, enhanced_arr)
    return metrics


def _image_files(root: str | Path) -> Iterable[Path]:
    root = Path(root)
    for suffix in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"):
        yield from sorted(root.glob(suffix))


def evaluate_directory(enhanced_dir: str | Path, reference_dir: str | Path | None = None) -> Dict[str, float]:
    enhanced_paths = list(_image_files(enhanced_dir))
    if not enhanced_paths:
        raise ValueError(f"No images found in {enhanced_dir}")

    all_metrics = []
    for enhanced_path in enhanced_paths:
        reference_path = None
        if reference_dir is not None:
            candidate = Path(reference_dir) / enhanced_path.name
            if candidate.exists():
                reference_path = candidate
        all_metrics.append(evaluate_image_pair(enhanced_path, reference_path))

    keys = sorted({key for item in all_metrics for key in item})
    return {key: float(np.mean([item[key] for item in all_metrics if key in item])) for key in keys}

