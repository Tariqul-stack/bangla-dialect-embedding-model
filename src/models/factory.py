"""Single place that turns a config into a model (and picks the matching tokenizer)."""

from __future__ import annotations

import torch.nn as nn

from src.models.baselines import BanglaBERTBaseline, Gemma2Baseline
from src.models.encoder import SSMEncoder

SSM_ARCHITECTURES = ("mamba1", "mamba2", "mamba3")


def tokenizer_name(model_cfg: dict, default: str) -> str:
    """Pre-trained baselines must use their own tokenizer; SSM models use the configured one."""
    arch = model_cfg.get("architecture", "mamba2")
    if arch == "banglabert":
        return model_cfg.get("banglabert_model", "sagorsarker/bangla-bert-base")
    if arch == "gemma2":
        return model_cfg.get("gemma_model", "google/gemma-2-2b-it")
    return default


def build_model(model_cfg: dict, vocab_size: int | None = None, pad_token_id: int = 0) -> nn.Module:
    arch = model_cfg.get("architecture", "mamba2")
    embed_dim = model_cfg.get("embed_dim", 128)
    dropout = model_cfg.get("dropout", 0.1)

    if arch == "banglabert":
        return BanglaBERTBaseline(
            model_name=model_cfg.get("banglabert_model", "sagorsarker/bangla-bert-base"),
            embed_dim=embed_dim, dropout=dropout,
            freeze=model_cfg.get("freeze_backbone", True),
            pooling=model_cfg.get("pooling", "mean"),
        )
    if arch == "gemma2":
        return Gemma2Baseline(
            model_name=model_cfg.get("gemma_model", "google/gemma-2-2b-it"),
            embed_dim=embed_dim, dropout=dropout,
            freeze=model_cfg.get("freeze_backbone", True),
        )
    if arch in SSM_ARCHITECTURES:
        return SSMEncoder(
            architecture=arch,
            vocab_size=vocab_size or model_cfg.get("vocab_size", 101_975),
            d_model=model_cfg.get("d_model", 128),
            n_layers=model_cfg.get("n_layers", 2),
            embed_dim=embed_dim,
            d_state=model_cfg.get("d_state", 16),
            d_conv=model_cfg.get("d_conv", 4),
            expand=model_cfg.get("expand", 2),
            headdim=model_cfg.get("headdim", 64),
            dropout=dropout,
            max_seq_len=model_cfg.get("max_position", 512),
            pad_token_id=pad_token_id,
            use_cuda_kernels=model_cfg.get("use_cuda_kernels", False),
        )
    raise ValueError(f"Unknown architecture '{arch}'. "
                     f"Choose from {SSM_ARCHITECTURES + ('banglabert', 'gemma2')}")


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
