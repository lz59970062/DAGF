from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml

from .dagf import DAGF, score_head, simple_score_head


def _read_config(config_path: str | Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_dagf_from_config(config: Dict[str, Any], device: str = "auto") -> DAGF:
    model_cfg = config.get("model", config)
    head_name = model_cfg.get("score_head", "attention")
    head_cls = simple_score_head if head_name == "simple" else score_head

    model = DAGF(
        model_name=model_cfg.get("backbone", "dinov3"),
        device=device,
        visual_only=True,
        iqa_query=model_cfg.get("iqa_query", True),
        dpt_features=model_cfg.get("dpt_features", 128),
        dpt_out_channels=model_cfg.get("dpt_out_channels", [128, 256, 512, 512]),
        outmap_channel=model_cfg.get("qmap_channels", model_cfg.get("outmap_channel", 32)),
        use_attention_head=model_cfg.get("use_attention_head", True),
        use_cayley=model_cfg.get("use_cayley", True),
        use_linear=model_cfg.get("use_linear", False),
        pretrained=model_cfg.get("pretrained_backbone", True),
        head_dropout=model_cfg.get("head_dropout", model_cfg.get("drop_out", 0.0)),
        worst_k_ratio=model_cfg.get("worst_k_ratio", 0.1),
        worst_k_mix_lambda=model_cfg.get("worst_k_mix_lambda", 0.5),
        use_worstk_with_attention=model_cfg.get("use_worstk_with_attention", False),
        attention_mix_lambda=model_cfg.get("attention_mix_lambda", 0.5),
        use_random_pool=model_cfg.get("use_random_pool", True),
        use_multi_channel_attention=model_cfg.get("use_multi_channel_attention", False),
        score_head=head_cls,
    )
    return model


def _extract_state_dict(obj: Any) -> Dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        for key in ("model", "state_dict", "module", "model_state_dict"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
    return obj


def _strip_prefixes(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    prefixes = ("module.", "model.")
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
                    changed = True
        cleaned[new_key] = value
    return cleaned


def load_dagf_checkpoint(
    config_path: str | Path,
    checkpoint_path: Optional[str | Path] = None,
    device: str = "auto",
    strict: bool = False,
) -> DAGF:
    config = _read_config(config_path)
    model = build_dagf_from_config(config, device=device)

    if checkpoint_path is None:
        return model

    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.is_dir():
        for name in ("pytorch_model.bin", "model.safetensors", "checkpoint.pt", "model.pt"):
            candidate = checkpoint_path / name
            if candidate.exists():
                checkpoint_path = candidate
                break

    if checkpoint_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(checkpoint_path))
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu")

    state_dict = _strip_prefixes(_extract_state_dict(state_dict))
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    if missing:
        print(f"[DAGF] Missing keys: {len(missing)}")
    if unexpected:
        print(f"[DAGF] Unexpected keys: {len(unexpected)}")
    return model

