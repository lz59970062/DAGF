# Using DAGF During Enhancement Training

DAGF is a training-time prior. The enhancement model architecture does not need DAGF at inference time.

Given an enhanced image `I_enhanced` and paired reference `I_ref`, a frozen DAGF GuideNet produces:

```python
G_enhanced = sigmoid(guidenet(I_enhanced)[0])
G_ref = sigmoid(guidenet(I_ref)[0])
```

The positive guidance gap is converted to a detached spatial weight and applied to paired reconstruction residuals:

```python
from dagf.train.guidance_loss import dagf_guidance_loss

with torch.no_grad():
    enhanced_guidance = torch.sigmoid(guidenet(enhanced)[0])
    reference_guidance = torch.sigmoid(guidenet(reference)[0])

loss_dagf = dagf_guidance_loss(
    enhanced=enhanced,
    reference=reference,
    enhanced_guidance=enhanced_guidance,
    reference_guidance=reference_guidance,
    base_weight=0.3,
)

loss = loss_enhancer_native + 2.0 * loss_dagf
```

The paper uses `lambda_DAG = 2.0` and `base_weight = 0.3` for Pix2Pix-Turbo experiments.

## Exporting Weights for Debugging

```bash
python scripts/export_guidance_weights.py \
  --config configs/dagf_vitl16.yaml \
  --checkpoint outputs/dagf_vitl16/best_model \
  --enhanced path/to/enhanced.png \
  --reference path/to/reference.png \
  --output outputs/weights/sample_weight.png
```

