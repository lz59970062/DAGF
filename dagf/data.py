#!/usr/bin/env python3
"""
Datasets for pairwise image quality training from a YAML file of good/bad pairs,
and a composite dataset to mix multiple homogeneous datasets.

Expected YAML format (large file supported):

metadata:
  created_at: '2025-08-23T17:06:59.859556'
  num_pairs: 4156
  num_images: 26771
pairs:
- good: images/xxxx.jpg
  good_subjective_score: null
  good_subjective_meta: null
  bads:
  - file: images/yyy.jpg
    subjective_score: null
    subjective_meta: null
  - file: images/zzz.jpg
    subjective_score: null
    subjective_meta: null
... (repeated)

Each sample from YamlPairsDataset returns exactly one pair (good_image, bad_image) and an optional info dict.
If multiple bads are listed for a good image, one is sampled per __getitem__ call (either deterministic or random).
An optional postprocess_hook(image, path, is_good) can augment the output (e.g., pseudo labels) and is returned in the info dict.
"""

import os
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Any

import numpy as np
import yaml
import io
from PIL import Image, ImageFilter

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


def _open_rgb_image(image_path: Path) -> Image.Image:
    image = Image.open(image_path)
    if image.mode != 'RGB':
        image = image.convert('RGB')
    return image


# ------------------------------------------------------------------
# Mask geometric transform helpers
# Applied IN __getitem__ BEFORE tensor conversion, using the same
# SynchronizedTransforms _shared_state that was used for bad_img.
# ------------------------------------------------------------------

from dagf.train.transforms import (
    transform_mask_with_sync, build_mask_transforms,
    MaskRandomSafeSquareCrop, MaskCenterSquareCrop,
    MaskResize, MaskRandomHorizontalFlip,
)
from dagf.train.transforms import create_synchronized_transforms
from dagf.train.degree_fn import (
    gaussian_blur,
    random_gaussian_blur,
    color_shift,
    random_color_shift,
    combined_degrade,
    identity,
    random_mosaic,
    random_mpeg_compression,
    random_salt_and_pepper_noise,
    random_motion_blur,
    random_local_degrade,
)


class PairsDataset(Dataset):
    """
    Dataset that loads good/bad image pairs from a YAML file.

    Each __getitem__ returns:
      - good_tensor, bad_tensor, info_dict

    Where transforms are applied separately to good/bad if provided.
    A postprocess_hook can compute pseudo-labels or additional metadata using PIL image or tensors.
    """

    def __init__(
        self,
        yaml_path: str,
        root_dir: Optional[str] = None,
        transform_good: Optional[Callable[[Image.Image], Any]] = None,
        transform_bad: Optional[Callable[[Image.Image], Any]] = None,
        sample_mode: str = 'random',
        seed: Optional[int] = None,
        test_mode=False, 
        postprocess_hook: Optional[Callable[[Any, str, bool], Dict[str, Any]]] = None,
    ) -> None:
        """
        Args:
            yaml_path: Path to YAML file with the given schema.
            root_dir: Optional root directory to resolve image paths; if None, use YAML file's parent.
            transform_good: Transform applied to good image (PIL -> tensor or other), optional.
            transform_bad: Transform applied to bad image, optional. Defaults to transform_good if None.
            sample_mode: 'random' or 'round_robin' to select among multiple bads.
            seed: Optional RNG seed for deterministic sampling.
            postprocess_hook: Optional function(image, path, is_good) -> dict; executed after transform.
        """
        self.yaml_path = Path(yaml_path)
        self.root_dir = Path(root_dir) if root_dir is not None else self.yaml_path.parent
        self.transform_good = transform_good
        self.transform_bad = transform_bad if transform_bad is not None else transform_good
        self.sample_mode = sample_mode
        self.postprocess_hook = postprocess_hook
        self.test_mode = test_mode 
        if seed is not None:
            self._rng = random.Random(seed)
        else:
            self._rng = random.Random()

        with open(self.yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        if not isinstance(data, dict) or 'pairs' not in data:
            raise ValueError(f"Invalid YAML format: top-level 'pairs' key not found in {yaml_path}")

        pairs: List[dict] = data['pairs'] or []
        self._entries: List[Tuple[str, List[str]]] = []

        for item in pairs:
            good_rel = item.get('good')
            bad_list = item.get('bads', [])
            if not good_rel or not bad_list:
                continue
            good_path = str(self.root_dir / good_rel)
            bad_paths = []
            for bad in bad_list:
                # bad could be a dict with key 'file' or a direct string, handle both
                if isinstance(bad, dict):
                    bad_rel = bad.get('file')
                else:
                    bad_rel = str(bad)
                if not bad_rel:
                    continue
                bad_paths.append(str(self.root_dir / bad_rel))
            if len(bad_paths) == 0:
                continue
            self._entries.append((good_path, bad_paths))

        if len(self._entries) == 0:
            raise ValueError(f"No valid pairs loaded from {yaml_path}")

        # For round-robin sampling maintain an index per entry
        if self.sample_mode == 'round_robin':
            self._rr_indices = [0 for _ in self._entries]
        else:
            self._rr_indices = None

    def __len__(self) -> int:
        return len(self._entries)

    def _select_bad(self, idx: int) -> str:
        good_path, bads = self._entries[idx]
        if self.sample_mode == 'random' or len(bads) == 1 or self._rr_indices is None:
            return bads[self._rng.randrange(len(bads))]
        # round robin
        rr = self._rr_indices[idx]
        selected = bads[rr]
        self._rr_indices[idx] = (rr + 1) % len(bads)
        return selected

    def __getitem__(self, idx: int) -> Tuple[Any, Any, Dict[str, Any]]:
        good_path, _ = self._entries[idx]
        bad_path = self._select_bad(idx)

        good_img = _open_rgb_image(Path(good_path))
        if self.test_mode:  # 测试模式下，bad图像和good图像相同
            bad_img = good_img
        else:
            bad_img = _open_rgb_image(Path(bad_path))

        # 检查是否为同步变换，如果是则设置相同的随机状态
        if (hasattr(self.transform_good, '_set_random_state') and 
            hasattr(self.transform_bad, '_set_random_state')):
            # 生成随机状态
            import random
            import torch
            import numpy as np
            
            random_state = {
                'random': random.getstate(),
                'torch': torch.get_rng_state(),
                'numpy': np.random.get_state()
            }
            
            # 设置相同的随机状态
            self.transform_good._set_random_state(random_state)
            self.transform_bad._set_random_state(random_state)

        # 同步随机参数（若有），然后应用变换
        good_out = self.transform_good(good_img) if self.transform_good is not None else good_img
        bad_out = self.transform_bad(bad_img) if self.transform_bad is not None else bad_img

        info: Dict[str, Any] = {
            'good_path': good_path,
            'bad_path': bad_path,
            'index': idx,
            'test_mode': self.test_mode,
            'degradation': 'none',  # 保持与NoRefPairsDataset的info结构一致
            'defect_mask': None,     # PairsDataset没有合成缺陷mask，保持key一致
        }

        if self.postprocess_hook is not None:
            try:
                # allow hook to use transformed outputs (e.g., tensors)
                hook_good = self.postprocess_hook(good_out, good_path, True)
                hook_bad = self.postprocess_hook(bad_out, bad_path, False)
                if isinstance(hook_good, dict):
                    info.update({f'good_{k}': v for k, v in hook_good.items()})
                if isinstance(hook_bad, dict):
                    info.update({f'bad_{k}': v for k, v in hook_bad.items()})
            except Exception as e:
                info['hook_error'] = str(e)

        return good_out, bad_out, info


def build_pairs_dataset(dataset_cfg: Dict[str, Any], aug_config: Dict[str, Any], split: str, tfm) -> Dataset:
    """Build DAGF pair-ranking datasets from YAML pair files."""
    split_cfg = dataset_cfg.get(split, {}) or {}
    yamls = split_cfg.get("yamls", []) or []
    ds_list = []
    weights = split_cfg.get("sampling_weights", None)
    transform_good = transform_bad = tfm

    for item in yamls:
        yaml_path = item.get("path")
        root_dir = item.get("root")
        if not yaml_path:
            continue

        use_dynamic = split == "train" and aug_config.get("train_aug", {}).get("dynamic_size", False)
        if use_dynamic:
            transform_good = T.Lambda(lambda x: x)
            transform_bad = T.Lambda(lambda x: x)
        elif hasattr(tfm, "transforms"):
            transform_good, transform_bad = create_synchronized_transforms(tfm.transforms, tfm.transforms)
        else:
            transform_good = transform_bad = tfm

        ds_list.append(
            PairsDataset(
                yaml_path=yaml_path,
                root_dir=root_dir,
                transform_good=transform_good,
                transform_bad=transform_bad,
                sample_mode=split_cfg.get("sample_mode", "random"),
                seed=split_cfg.get("seed", None),
                test_mode=dataset_cfg.get("test_mode", False),
            )
        )

    single_good_dir = dataset_cfg.get("train", {}).get("single_good_folder")
    if single_good_dir and split == "train":
        ds_list.append(
            NoRefPairsDataset(
                good_dir=single_good_dir,
                transform_good=transform_good,
                transform_bad=transform_bad,
                degrade_fns=[
                    gaussian_blur(),
                    random_gaussian_blur(),
                    color_shift(),
                    random_color_shift(),
                    combined_degrade(),
                    identity(),
                    random_mosaic(),
                    random_mpeg_compression(),
                    random_salt_and_pepper_noise(),
                    random_motion_blur(),
                    random_local_degrade(random_gaussian_blur()),
                    random_local_degrade(random_mosaic()),
                    random_local_degrade(random_mpeg_compression()),
                    random_local_degrade(random_motion_blur()),
                    random_local_degrade(random_color_shift()),
                ],
                seed=split_cfg.get("seed", None),
            )
        )
        if weights is not None:
            weights = list(weights) + [dataset_cfg.get("train", {}).get("single_good_folder_weight", 1.0)]

    if not ds_list:
        raise ValueError(f"No DAGF YAML datasets configured for split={split}")
    if len(ds_list) == 1:
        return ds_list[0]
    return CompositeDataset(ds_list, sampling_weights=weights, seed=split_cfg.get("seed", None))


class CompositeDataset(Dataset):
    """
    Composite dataset that mixes multiple homogeneous datasets (same output schema).

    You can provide per-dataset sampling weights, or it will sample uniformly across datasets by size.
    Each __getitem__ returns the sample from one of the underlying datasets.
    """

    def __init__(
        self,
        datasets: List[Dataset],
        sampling_weights: Optional[List[float]] = None,
        seed: Optional[int] = None,
    ) -> None:
        if not datasets:
            raise ValueError('CompositeDataset requires at least one dataset')
        self.datasets = datasets
        self._sizes = [len(d) for d in datasets]
        self._cum_sizes = []
        total = 0
        self.is_testmode = self.datasets[0].test_mode if hasattr(self.datasets[0],'test_mode') else False
        for size in self._sizes:
            total += size
            self._cum_sizes.append(total)

        if sampling_weights is not None:
            if len(sampling_weights) != len(datasets):
                raise ValueError('sampling_weights length must match number of datasets')
            s = sum(sampling_weights)
            if s <= 0:
                raise ValueError('sampling_weights must sum to > 0')
            self._weights = [w / s for w in sampling_weights]
        else:
            # default: proportion by dataset size
            total_size = float(sum(self._sizes))
            self._weights = [sz / total_size for sz in self._sizes]

        self._rng = random.Random(seed) if seed is not None else random.Random()

        # Compute a nominal length: sum of sizes for a full epoch across datasets
        self._length = sum(self._sizes)

    def __len__(self) -> int:
        return self._length

    def _sample_dataset_index(self) -> int:
        r = self._rng.random()
        acc = 0.0
        for i, w in enumerate(self._weights):
            acc += w
            if r <= acc:
                return i
        return len(self._weights) - 1

    def __getitem__(self, idx: int):
        # ignore idx for stochastic mixing; optionally can map to per-dataset idx if desired
        ds_idx = self._sample_dataset_index()
        dataset = self.datasets[ds_idx]
        # sample an item index within that dataset uniformly
        item_idx = self._rng.randrange(len(dataset))
        sample = dataset[item_idx]

        # Optionally attach dataset source info when sample is a tuple with an info dict
        if isinstance(sample, tuple) and len(sample) >= 3 and isinstance(sample[-1], dict):
            info = dict(sample[-1])
            info['source_dataset'] = ds_idx
            return (*sample[:-1], info)
        return sample


# __all__ = [
#     'PairsDataset',
#     'CompositeDataset',
#     'NoRefPairsDataset',
# ]


class NoRefPairsDataset(Dataset):
    """
    No-reference version of the pairs dataset: only a directory of "good" images is provided.
    For each good image the dataset returns (good_out, bad_out, info) where bad_out is produced
    on-the-fly by applying a degradation function (or sampling from a list of degradations).

    Args:
        good_dir: path to directory containing good images (recursively scanned).
        transform_good: transform applied to good image (PIL -> tensor or other), optional.
        transform_bad: transform applied to degraded image, optional. Defaults to transform_good if None.
        degrade_fn: Optional callable (PIL.Image -> PIL.Image) applied to produce bad image.
        degrade_fns: Optional list of callables; if provided, one is sampled per item.
        sampling_weights: Optional weights for sampling from degrade_fns.
        seed: RNG seed for deterministic behavior.
        test_mode: if True, bad image == good image (no degradation).
        postprocess_hook: same semantics as in PairsDataset.
    """

    def __init__(
        self,
        good_dir: str,
        transform_good: Optional[Callable[[Image.Image], Any]] = None,
        transform_bad: Optional[Callable[[Image.Image], Any]] = None,
        degrade_fn: Optional[Callable[[Image.Image], Image.Image]] = None,
        degrade_fns: Optional[List[Callable[[Image.Image], Image.Image]]] = None,
        sampling_weights: Optional[List[float]] = None,
        seed: Optional[int] = None,
        test_mode: bool = False,
        postprocess_hook: Optional[Callable[[Any, str, bool], Dict[str, Any]]] = None,
    ) -> None:
        self.good_dir = Path(good_dir)
        if not self.good_dir.exists():
            raise ValueError(f'good_dir does not exist: {good_dir}')
        self.transform_good = transform_good
        self.transform_bad = transform_bad if transform_bad is not None else transform_good
        self.postprocess_hook = postprocess_hook
        self.test_mode = test_mode

        if seed is not None:
            self._rng = random.Random(seed)
        else:
            self._rng = random.Random()

        # Collect image files under good_dir (simple extension filter)
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        self._good_paths: List[str] = []
        for root, _, files in os.walk(self.good_dir):
            for fn in files:
                if Path(fn).suffix.lower() in exts:
                    self._good_paths.append(str(Path(root) / fn))

        if len(self._good_paths) == 0:
            raise ValueError(f'No images found in good_dir: {good_dir}')

        # Prepare degradation functions sampling
        if degrade_fns is not None and len(degrade_fns) > 0:
            self._degrade_fns = degrade_fns 
            print(f'NoRefPairsDataset: using {len(degrade_fns)} degradation functions.')
            if sampling_weights is not None:
                if len(sampling_weights) != len(degrade_fns):
                    raise ValueError('sampling_weights length must match degrade_fns')
                s = sum(sampling_weights)
                if s <= 0:
                    raise ValueError('sampling_weights must sum to > 0')
                self._weights = [w / s for w in sampling_weights]
            else:
                self._weights = [1.0 / len(degrade_fns) for _ in degrade_fns]
            self._single_degrade = None
        else:
            self._degrade_fns = None
            self._weights = None
            self._single_degrade = degrade_fn or self._default_degrade_fn

    def __len__(self) -> int:
        return len(self._good_paths)

    def _sample_degrade_index(self) -> int:
        r = self._rng.random()
        acc = 0.0
        for i, w in enumerate(self._weights):
            acc += w
            if r <= acc:
                return i
        return len(self._weights) - 1

    def _default_degrade_fn(self, img: Image.Image) -> Image.Image:
        """A simple, fast default degradation: random JPEG compression, optional downsample+upsample,
        and light Gaussian blur. Returns a PIL.Image.
        """
        # Randomly choose operations
        out = img.copy()
        # random downscale/upscale
        if self._rng.random() < 0.5:
            w, h = out.size
            scale = self._rng.uniform(0.3, 0.95)
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            out = out.resize((nw, nh), resample=Image.BILINEAR)
            out = out.resize((w, h), resample=Image.BILINEAR)

        # random gaussian blur
        if self._rng.random() < 0.5:
            radius = self._rng.uniform(0.0, 2.0)
            out = out.filter(ImageFilter.GaussianBlur(radius))

        # random JPEG compression by saving to bytes
        q = int(self._rng.uniform(10, 90))
        bio = io.BytesIO()
        out.save(bio, format='JPEG', quality=q)
        bio.seek(0)
        out = Image.open(bio).convert('RGB')
        return out

    def __getitem__(self, idx: int) -> Tuple[Any, Any, Dict[str, Any]]:
        good_path = self._good_paths[idx]
        good_img = _open_rgb_image(Path(good_path))

        if self.test_mode:
            bad_img = good_img
            degrade_name = 'test_mode_noop'
            defect_mask = None
        else:
            if self._degrade_fns is not None:
                di = self._sample_degrade_index()
                fn = self._degrade_fns[di]
                try:
                    result = fn(good_img)
                except Exception:
                    result = self._default_degrade_fn(good_img)
                degrade_name = getattr(fn, '__name__', f'degrade_{di}')
            else:
                fn = self._single_degrade
                try:
                    result = fn(good_img)
                except Exception:
                    result = self._default_degrade_fn(good_img)
                degrade_name = getattr(fn, '__name__', 'single_degrade')

            # Support both old API (returns Image) and new API (returns (Image, mask))
            if isinstance(result, tuple):
                bad_img, defect_mask = result
            else:
                bad_img = result
                defect_mask = None

        # 同步随机变换支持（同 PairsDataset）
        if (hasattr(self.transform_good, '_set_random_state') and 
            hasattr(self.transform_bad, '_set_random_state')):
            import random as _random
            import torch as _torch
            import numpy as _np
            random_state = {
                'random': _random.getstate(),
                'torch': _torch.get_rng_state(),
                'numpy': _np.random.get_state()
            }
            self.transform_good._set_random_state(random_state)
            self.transform_bad._set_random_state(random_state)

        good_out = self.transform_good(good_img) if self.transform_good is not None else good_img
        bad_out = self.transform_bad(bad_img) if self.transform_bad is not None else bad_img

        # Transform defect_mask using the SAME geometric ops as bad_out
        # Only SynchronizedTransforms have the shared_state needed for exact mirroring.
        # In dynamic_size=true mode, transform_bad is a plain identity lambda, so
        # we can't transform the mask here. In that case keep the raw numpy mask so
        # the collate function can apply the geometric transforms later.
        defect_mask_tensor = None
        if defect_mask is not None:
            if hasattr(self.transform_bad, 'snapshot_shared_state'):
                # SynchronizedTransforms: snapshot its state after bad_img is processed
                snap = self.transform_bad.snapshot_shared_state()
                defect_mask_tensor = transform_mask_with_sync(defect_mask, self.transform_bad, snap)
                # Restore so the state is clean for the next item
                self.transform_bad.restore_shared_state(snap)
            else:
                # Plain transform (identity in dynamic_size mode): keep raw numpy mask
                # so collate can apply geometric transforms later
                defect_mask_tensor = defect_mask

        info: Dict[str, Any] = {
            'good_path': good_path,
            'bad_path': '<degraded>',
            'degradation': degrade_name,
            'index': idx,
            'test_mode': self.test_mode,
            'defect_mask': defect_mask_tensor,  # torch.Tensor [1, H, W] or None
        }

        if self.postprocess_hook is not None:
            try:
                hook_good = self.postprocess_hook(good_out, good_path, True)
                hook_bad = self.postprocess_hook(bad_out, '<degraded>', False)
                if isinstance(hook_good, dict):
                    info.update({f'good_{k}': v for k, v in hook_good.items()})
                if isinstance(hook_bad, dict):
                    info.update({f'bad_{k}': v for k, v in hook_bad.items()})
            except Exception as e:
                info['hook_error'] = str(e)

        return good_out, bad_out, info
