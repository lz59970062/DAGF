#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from dagf.inference import IQAModel, guidance_to_uint8


def main() -> None:
    parser = argparse.ArgumentParser(description="Save DAGF guidance heatmap and overlay.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", default="outputs/guidance_vis")
    parser.add_argument("--device", default=None)
    parser.add_argument("--image-size", type=int, default=448)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = IQAModel(args.config, args.checkpoint, device=args.device, image_size=args.image_size)
    result = model.predict(args.image)
    heat_gray = guidance_to_uint8(result["guidance_field"])
    heat_rgb = cv2.applyColorMap(255 - heat_gray, cv2.COLORMAP_JET)
    image = np.asarray(Image.open(args.image).convert("RGB").resize((heat_gray.shape[1], heat_gray.shape[0])))
    overlay = cv2.addWeighted(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), 0.55, heat_rgb, 0.45, 0)

    stem = Path(args.image).stem
    cv2.imwrite(str(out_dir / f"{stem}_guidance_heatmap.png"), heat_rgb)
    cv2.imwrite(str(out_dir / f"{stem}_guidance_overlay.png"), overlay)
    print(f"DAGF score: {result['score']:.6f}")
    print(f"Saved visualizations to {out_dir}")


if __name__ == "__main__":
    main()

