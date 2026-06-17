#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from dagf.inference import IQAModel, guidance_to_uint8


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DAGF inference on one image.")
    parser.add_argument("--config", required=True, help="Path to DAGF YAML config.")
    parser.add_argument("--checkpoint", default=None, help="Path to model checkpoint or checkpoint directory.")
    parser.add_argument("--image", required=True, help="Input image path.")
    parser.add_argument("--output", default=None, help="Optional output guidance map path.")
    parser.add_argument("--device", default=None, help="cuda, cpu, or omitted for auto.")
    parser.add_argument("--image-size", type=int, default=448)
    args = parser.parse_args()

    model = IQAModel(args.config, args.checkpoint, device=args.device, image_size=args.image_size)
    result = model.predict(args.image)
    print(f"DAGF score: {result['score']:.6f}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(guidance_to_uint8(result["guidance_field"])).save(out)
        print(f"Saved guidance map to {out}")


if __name__ == "__main__":
    main()

