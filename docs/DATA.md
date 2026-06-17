# Data Preparation

DAGF trains the guidance network from degradation-ranking pairs.

## Pair-Ranking YAML

Each YAML file contains high-reliability images and one or more degraded variants:

```yaml
metadata:
  split: train
pairs:
  - good: reference/img_0001.png
    bads:
      - file: degraded/img_0001_hazy.png
      - file: degraded/img_0001_blur.png
```

Paths are resolved with the `root` field in the training config:

```yaml
dataset:
  train:
    yamls:
      - path: data/train_pairs.yaml
        root: data/images
```

## Recommended Splits

Use only official training splits to build DAGF ranking pairs. Keep evaluation splits excluded from:

- GuideNet pair-ranking training
- synthetic local/global degradation
- enhancement-network training

This mirrors the leakage-avoidance protocol described in the paper.

## Optional No-Reference Clean Pool

For weak local defect ordering, set:

```yaml
dataset:
  train:
    single_good_folder: data/noref_clean
    single_good_folder_weight: 1.0
```

Images from this folder are synthetically degraded on the fly and used for local defect-ordering regularization.

