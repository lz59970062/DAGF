# Training DAGF GuideNet

1. Install the package:

```bash
pip install -e .
```

2. Point DAGF to a local DINOv3 checkout:

```bash
export DAGF_DINOV3_REPO=/path/to/dinov3
```

3. Edit `configs/dagf_vitl16.yaml` and set the training/validation YAML files.

4. Launch training:

```bash
bash scripts/train_dagf.sh -c configs/dagf_vitl16.yaml -g 1 -p fp16
```

## Paper-Style Defaults

- Backbone: frozen DINOv3 ViT-L/16
- Input size: 448 x 448
- DPT feature dimension: 128
- Guidance channels: 16
- Queries: Cayley-orthogonalized
- Score head: spatial attention + Worst-k
- Worst-k ratio: 0.1
- Optimizer: AdamW
- Epochs: 20

## Outputs

By default, checkpoints and logs are saved to:

```text
outputs/dagf_vitl16/
```

The `.gitignore` intentionally excludes checkpoints and generated outputs.

