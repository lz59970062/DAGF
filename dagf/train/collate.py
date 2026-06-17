import random
import numpy as np
import torch
import torchvision.transforms as T
from typing import Callable, Any
from torch.nn import functional as F
from dagf.train.transforms import (
    create_train_transforms, create_synchronized_transforms,
    build_mask_transforms,
    MaskRandomSafeSquareCrop, MaskCenterSquareCrop,
    MaskResize, MaskRandomHorizontalFlip,
)


# ------------------------------------------------------------------
# Dynamic-size collate (per-batch-size training)
# ------------------------------------------------------------------

def dynamic_pair_collate(aug_config: dict) -> Callable:
    """
    Collate fn for dynamic-size training:
    - Randomly selects image size per batch
    - Applies synchronized (good, bad) transforms
    - Extracts and transforms defect_mask from info dict
      using the SAME geometric ops as bad_img
    Returns a tuple (good_batch, bad_batch, info_batch, defect_masks)
    where defect_masks is torch.Tensor [B, 1, H, W] (0/1), or None
    """
    def _collate(batch):
        size_options = aug_config.get('train_aug', {}).get('size_options',
                                                           [336, 364, 392, 384, 448, 504])
        selected_size = random.choice(size_options)
        base_tfm = create_train_transforms(
            img_size=selected_size,
            interpolation=aug_config.get('interpolation', 'bilinear'),
            use_random_crop=bool(aug_config.get('train_aug', {}).get('random_crop', True)),
            jitter_ratio=0.2,
        )
        sync_good, sync_bad = create_synchronized_transforms(
            base_tfm.transforms, base_tfm.transforms
        )

        # Build mask transform list that mirrors the geometric ops
        mask_tfms = build_mask_transforms(base_tfm.transforms)

        # For mask transformation we need to replay the SAME random crop/flip decisions
        # that sync_bad used on bad_img. We do this by capturing Python's global random
        # state right BEFORE sync_bad runs (when _shared_state['pre'] is set), then
        # replaying it for the mask with _collate_defect_masks.
        defect_masks_raw = []
        bad_random_states = []  # Python random state BEFORE sync_bad runs
        good_tensors = []
        bad_tensors = []

        for good_img, bad_img, info in batch:
            defect_masks_raw.append(info.get('defect_mask', None))

            # sync_good runs: sets _shared_state['pre'] to its pre-state
            good_tensors.append(sync_good(good_img))

            # Capture random state RIGHT BEFORE sync_bad (when _shared_state['pre']
            # has been set for bad_img's transform sequence)
            bad_random_states.append(random.getstate())

            # sync_bad runs: uses the pre-state from _shared_state for bad_img transforms
            bad_tensors.append(sync_bad(bad_img))

        good_batch = torch.stack(good_tensors, dim=0)
        bad_batch = torch.stack(bad_tensors, dim=0)

        # Collate info dicts, replacing None defect_masks with zeros so
        # default_collate never sees None in dict values.
        all_keys = set()
        for _, _, info in batch:
            all_keys.update(info.keys())
        info_batch = {}
        for key in all_keys:
            values = [info.get(key) for _, _, info in batch]
            non_none = [v for v in values if v is not None]
            if not non_none:
                info_batch[key] = values  # all None
            elif isinstance(non_none[0], (int, float, str, bool)):
                info_batch[key] = values
            else:
                from torch.utils.data._utils.collate import default_collate
                try:
                    info_batch[key] = default_collate([{key: v} for v in values])
                except TypeError:
                    # value type not supported by default_collate (e.g. PIL Image)
                    info_batch[key] = values

        defect_masks = _collate_defect_masks(
            defect_masks_raw, mask_tfms, bad_random_states, selected_size
        )
        return (good_batch, bad_batch, info_batch, defect_masks)

    return _collate


def _collate_defect_masks(
    masks: list,
    mask_tfms: list,
    bad_random_states: list,
    target_size: int
) -> Any:
    """
    Apply geometric mask transforms (crop, resize, flip) to each raw numpy defect mask,
    exactly replaying the random decisions made during image transformation.

    bad_random_states: list of Python random.getstate() tuples captured BEFORE
    sync_bad was called on each image. Replaying these states through mask_tfms
    reproduces the identical crop position and flip decisions.

    IMPORTANT: Python random state is saved before applying mask transforms and
    restored afterward, so that the global random state is not corrupted across
    items in the batch or across batches.

    Returns torch.Tensor [B, 1, H, W] or None if all masks are None.
    """
    if all(m is None for m in masks):
        return None

    batch_tensors = []
    for mask, rng_state in zip(masks, bad_random_states):
        if mask is None:
            batch_tensors.append(
                torch.zeros(1, target_size, target_size, dtype=torch.float32)
            )
        else:
            # Ensure [C, H, W] format before transforms
            if mask.ndim == 2:
                mask = mask[np.newaxis, ...]
            mask_np = mask.astype(np.float32)

            # CRITICAL: save global RNG state before mask transforms, restore after.
            # This prevents cross-item contamination within the batch.
            saved_rng = random.getstate()
            random.setstate(rng_state)
            try:
                for tfm in mask_tfms:
                    mask_np = tfm(mask_np)
            finally:
                random.setstate(saved_rng)

            # Normalize to [1, H, W] torch tensor — assert shape
            assert mask_np.ndim in (2, 3), f"Mask after transforms must be 2D or 3D, got {mask_np.ndim}D"
            if mask_np.ndim == 2:
                mask_tensor = torch.from_numpy(mask_np[np.newaxis, ...]).float()
            else:
                mask_tensor = torch.from_numpy(mask_np).float()

            # Normalize to [0, 1]: some degrade functions (e.g., those using PIL NEAREST
            # upsampling) return uint8 [0, 255] masks. We need binary [0, 1] for the loss.
            # Detect value range and normalize accordingly.
            val_max = mask_tensor.max().item()
            if val_max > 1.0 + 1e-6:
                # Assume uint8 [0, 255] → normalize to [0, 1]
                mask_tensor = mask_tensor / 255.0
            # Clamp to [0, 1] to handle any intermediate values
            mask_tensor = mask_tensor.clamp(0.0, 1.0)
            batch_tensors.append(mask_tensor)

    # All masks have shape [1, H, W] at this point — pad to same spatial size
    max_h = max(t.size(1) for t in batch_tensors)
    max_w = max(t.size(2) for t in batch_tensors)
    padded = []
    for t in batch_tensors:
        _, h, w = t.size()
        padded.append(F.pad(t, (0, max_w - w, 0, max_h - h), value=0.0))
    return torch.stack(padded, dim=0)


# ------------------------------------------------------------------
# Fixed-size collate — used for both validation and non-dynamic training
# ------------------------------------------------------------------

def noref_pairs_collate(batch):
    """
    Collate fn for fixed-size (non-dynamic) training and validation.
    Geometric transforms (including mask) are already applied inside __getitem__.
    Returns: tuple (good_batch, bad_batch, info_batch, defect_masks)
             defect_masks is torch.Tensor [B, 1, H, W], NEVER None
             (None defect_masks are replaced with zeros so callers never need to handle None)
    """
    from torch.utils.data._utils.collate import default_collate

    good_batch = torch.stack([item[0] for item in batch], dim=0)
    bad_batch = torch.stack([item[1] for item in batch], dim=0)

    # Replace None defect_masks in info dicts BEFORE default_collate,
    # so default_collate never sees None in the dict values.
    # Use the good_batch spatial dimensions as reference — all images in a batch
    # share the same spatial size, so this is always correct.
    h, w = good_batch.shape[2], good_batch.shape[3]
    fallback = torch.zeros(1, h, w, dtype=torch.float32)

    for item in batch:
        if item[2].get('defect_mask') is None:
            item[2]['defect_mask'] = fallback

    info_batch = default_collate([item[2] for item in batch])

    raw_masks = [item[2]['defect_mask'] for item in batch]
    defect_masks = torch.stack(raw_masks, dim=0)
    return (good_batch, bad_batch, info_batch, defect_masks)
