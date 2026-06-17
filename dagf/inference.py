from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .models.checkpoint_loader import load_dagf_checkpoint


class IQAModel:
    """Small inference wrapper for a trained DAGF guidance network."""

    def __init__(
        self,
        config_path: str | Path,
        checkpoint_path: str | Path | None = None,
        device: str | None = None,
        image_size: int = 448,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = load_dagf_checkpoint(config_path, checkpoint_path, device=str(self.device))
        self.model.to(self.device).eval()
        self.image_size = image_size
        self.transform = transforms.Compose(
            [
                transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def _load_image(self, image: str | Path | Image.Image | torch.Tensor) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            tensor = image
            if tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)
            return tensor.to(self.device)
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = image.convert("RGB")
        return self.transform(image).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict_tensor(self, image: str | Path | Image.Image | torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        tensor = self._load_image(image)
        guidance_logits, score = self.model(tensor)
        guidance_field = torch.sigmoid(guidance_logits)
        return score, guidance_field

    @torch.no_grad()
    def predict(self, image: str | Path | Image.Image | torch.Tensor) -> dict:
        score, guidance_field = self.predict_tensor(image)
        return {
            "score": float(score.squeeze().detach().cpu()),
            "guidance_field": guidance_field.squeeze(0).detach().cpu(),
        }

    @torch.no_grad()
    def batch_predict(self, images: Iterable[str | Path | Image.Image | torch.Tensor]) -> list[dict]:
        return [self.predict(image) for image in images]


def guidance_to_uint8(guidance_field: torch.Tensor) -> np.ndarray:
    """Convert CxHxW or HxW guidance to a normalized uint8 heatmap."""
    if guidance_field.ndim == 3:
        guidance_field = guidance_field.mean(dim=0)
    arr = guidance_field.detach().float().cpu().numpy()
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    return (arr * 255.0).astype(np.uint8)


def resize_guidance(guidance_field: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if guidance_field.ndim == 3:
        guidance_field = guidance_field.unsqueeze(0)
    return F.interpolate(guidance_field, size=size, mode="bilinear", align_corners=False).squeeze(0)

