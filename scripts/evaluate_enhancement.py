#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dagf.eval import evaluate_directory


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate enhanced underwater images.")
    parser.add_argument("--enhanced-dir", required=True)
    parser.add_argument("--reference-dir", default=None)
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    metrics = evaluate_directory(args.enhanced_dir, args.reference_dir)
    print(json.dumps(metrics, indent=2, sort_keys=True))

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()

