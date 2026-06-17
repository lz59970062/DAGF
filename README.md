# DAGF

Official code skeleton for **DAGF: Degradation-Aware Guidance Field for Underwater Image Enhancement**.

DAGF trains a frozen-backbone guidance network over DINOv3 features. The learned dense field is used during underwater image enhancement training to reweight reconstruction errors in regions with stronger residual degradation evidence. At enhancement inference time, the enhancer runs normally; DAGF is only a training-time guidance prior.

## Highlights

- Frozen language-aligned DINOv3 ViT-L/16 backbone.
- DPT dense prediction head for multi-level feature aggregation.
- Cayley-parameterized orthogonal guidance queries.
- Defect-aware score head with spatial attention and Worst-k aggregation.
- Detached guidance-gap loss for plug-and-play UIE training.

## Repository Layout

```text
dagf/
  dagf/
    models/              # DAGF network, DINOv3 wrapper, DPT head
    train/               # pair-ranking losses, trainer, DAGF guidance loss
    eval/                # PSNR/SSIM/UCIQE/UIQM/NIQE helpers
    data.py              # YAML pair datasets and synthetic no-reference pairs
    inference.py         # lightweight checkpoint inference wrapper
  configs/
    dagf_vitl16.yaml     # paper-style GuideNet training config
    ablations/           # common ablation variants
    pairs_example.yaml   # pair-ranking data format example
  docs/                  # data, training, enhancement, evaluation notes
  examples/              # minimal YAML examples
  scripts/
    train_dagf.sh        # accelerate launch helper
    infer.py             # score and guidance-map inference
    visualize_guidance.py
    export_guidance_weights.py
    evaluate_enhancement.py
    evaluate_local_defect.py
```

## Installation

```bash
git clone https://github.com/lz59970062/DAGF.git
cd DAGF
pip install -e .
```

DAGF expects a local DINOv3 repository for `torch.hub.load`. Set:

```bash
export DAGF_DINOV3_REPO=/path/to/dinov3
```

Place the official DINOv3 weights where your DINOv3 checkout expects them, or adapt `dagf/models/backbones.py` to your local DINOv3 loading policy.

## Data Format

Training uses YAML files with high-reliability images and one or more degraded images:

```yaml
metadata:
  description: example
pairs:
  - good: reference/img_0001.png
    bads:
      - file: degraded/img_0001_hazy.png
      - file: degraded/img_0001_blur.png
```

Paths are resolved relative to the `root` entry in `configs/dagf_vitl16.yaml`.

See [docs/DATA.md](docs/DATA.md) for split and leakage-avoidance notes.

## Train DAGF GuideNet

Edit `configs/dagf_vitl16.yaml` so `dataset.train.yamls` and `dataset.val.yamls` point to your official training splits, then run:

```bash
bash scripts/train_dagf.sh -c configs/dagf_vitl16.yaml -g 1 -p fp16
```

The paper setting uses 448 x 448 inputs, DPT feature dimension 128, 16 guidance channels, Cayley orthogonal queries, attention pooling, and Worst-k ratio 0.1.

Additional notes are in [docs/TRAINING.md](docs/TRAINING.md). Common ablation variants are listed in [docs/ABLATIONS.md](docs/ABLATIONS.md).

## Inference

```bash
python scripts/infer.py \
  --config configs/dagf_vitl16.yaml \
  --checkpoint outputs/dagf_vitl16/best_model \
  --image examples/input.png \
  --output outputs/guidance.png
```

## Use DAGF as an Enhancement Training Loss

```python
import torch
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
loss = loss_pix2pix_turbo + 2.0 * loss_dagf
```

See [docs/ENHANCEMENT_GUIDANCE.md](docs/ENHANCEMENT_GUIDANCE.md) for the plug-and-play training workflow.

## Evaluation

```bash
python scripts/evaluate_enhancement.py \
  --enhanced-dir outputs/enhanced \
  --reference-dir data/test/reference \
  --output outputs/metrics.json
```

See [docs/EVALUATION.md](docs/EVALUATION.md) for guidance visualization, local-defect sensitivity, and no-reference metric usage.

## Notes

- Checkpoints and datasets are intentionally not included.
- The DINOv3 code and weights follow their original license and release terms.
- Before public release, add the final paper citation and the license selected by the project authors.
