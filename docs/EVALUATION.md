# Evaluation

## DAGF Guidance Inference

```bash
python scripts/infer.py \
  --config configs/dagf_vitl16.yaml \
  --checkpoint outputs/dagf_vitl16/best_model \
  --image examples/images/input.png \
  --output outputs/guidance.png
```

## Guidance Visualization

```bash
python scripts/visualize_guidance.py \
  --config configs/dagf_vitl16.yaml \
  --checkpoint outputs/dagf_vitl16/best_model \
  --image examples/images/input.png \
  --output-dir outputs/guidance_vis
```

## Local Defect Sensitivity

`scripts/evaluate_local_defect.py` provides the synthetic local-defect protocol used to probe whether the score head responds consistently to localized degradation.

## Enhanced Image Metrics

For paired evaluation:

```bash
python scripts/evaluate_enhancement.py \
  --enhanced-dir outputs/enhanced \
  --reference-dir data/test/reference \
  --output outputs/metrics.json
```

For no-reference evaluation:

```bash
python scripts/evaluate_enhancement.py \
  --enhanced-dir outputs/enhanced \
  --output outputs/noref_metrics.json
```

Implemented metrics include PSNR, SSIM, UCIQE, UIQM, and NIQE when available from the installed `scikit-image` version.

