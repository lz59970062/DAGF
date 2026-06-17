#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dagf.inference import IQAModel, guidance_to_uint8
from dagf.train.guidance_loss import dagf_guidance_weight


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DAGF guidance-gap weights for enhanced/reference pairs.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--enhanced", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-weight", type=float, default=0.3)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    model = IQAModel(args.config, args.checkpoint, device=args.device)
    enhanced_score, enhanced_guidance = model.predict_tensor(args.enhanced)
    reference_score, reference_guidance = model.predict_tensor(args.reference)

    image = Image.open(args.enhanced).convert("RGB")
    weight = dagf_guidance_weight(
        enhanced_guidance=enhanced_guidance,
        reference_guidance=reference_guidance,
        image_size=(image.height, image.width),
        base_weight=args.base_weight,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(guidance_to_uint8(weight.squeeze(0))).save(out)
    np.save(out.with_suffix(".npy"), weight.squeeze().detach().cpu().numpy())
    print(f"enhanced_score={float(enhanced_score.squeeze()):.6f} reference_score={float(reference_score.squeeze()):.6f}")
    print(f"Saved {out} and {out.with_suffix('.npy')}")


if __name__ == "__main__":
    main()

