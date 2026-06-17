from __future__ import annotations

import torch
import torch.nn.functional as F


def dagf_guidance_weight(
    enhanced_guidance: torch.Tensor,
    reference_guidance: torch.Tensor,
    image_size: tuple[int, int],
    base_weight: float = 0.3,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Convert the positive DAGF guidance gap into a detached spatial loss weight."""
    gap = F.relu(reference_guidance - enhanced_guidance)
    gap = gap.max(dim=1, keepdim=True).values
    norm = gap.amax(dim=(2, 3), keepdim=True)
    gap = gap / (norm + eps)
    weight = base_weight + (1.0 - base_weight) * gap
    weight = F.interpolate(weight, size=image_size, mode="bilinear", align_corners=False)
    return weight.detach()


def dagf_guidance_loss(
    enhanced: torch.Tensor,
    reference: torch.Tensor,
    enhanced_guidance: torch.Tensor,
    reference_guidance: torch.Tensor,
    base_weight: float = 0.3,
) -> torch.Tensor:
    """DAGF weighted paired reconstruction loss used as an auxiliary UIE objective."""
    weight = dagf_guidance_weight(
        enhanced_guidance=enhanced_guidance,
        reference_guidance=reference_guidance,
        image_size=enhanced.shape[-2:],
        base_weight=base_weight,
    )
    residual = (enhanced - reference).abs().mean(dim=1, keepdim=True)
    return (residual * weight).mean()

