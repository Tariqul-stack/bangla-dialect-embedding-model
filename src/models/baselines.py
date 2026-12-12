"""
Pre-trained Transformer baselines: frozen (or fine-tuned) encoder + the same
projection head as the SSM models, trained with the same contrastive loss.

Each baseline must be fed ids from ITS OWN tokenizer — see
``src.models.factory.tokenizer_name``.
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn as nn

from src.models.encoder import ProjectionHead, masked_mean


class HFEncoderBaseline(nn.Module):
    """
    Args:
        model_name : Hugging Face model id
        embed_dim  : output embedding size
        dropout    : dropout in the projection head
        freeze     : keep the pre-trained weights fixed (only the head trains)
        pooling    : "cls" or "mean"
    """

    def __init__(self, model_name: str, embed_dim: int = 128, dropout: float = 0.1,
                 freeze: bool = True, pooling: str = "mean", torch_dtype=None):
        super().__init__()
        from transformers import AutoModel

        kwargs = {"torch_dtype": torch_dtype} if torch_dtype is not None else {}
        self.backbone = AutoModel.from_pretrained(model_name, **kwargs)
        self.freeze = freeze
        self.pooling = pooling
        if freeze:
            self.backbone.requires_grad_(False)
            self.backbone.eval()
        hidden = self.backbone.config.hidden_size
        self.proj = ProjectionHead(hidden, embed_dim, dropout)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()              # no dropout inside a frozen encoder
        return self

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if self.freeze:
            # Frozen backbone: no gradients, and fp16 on GPU (2-3x faster on a T4).
            amp = (torch.autocast("cuda", dtype=torch.float16)
                   if input_ids.is_cuda else contextlib.nullcontext())
            with torch.no_grad(), amp:
                hidden = self.backbone(input_ids=input_ids,
                                       attention_mask=attention_mask).last_hidden_state
        else:
            hidden = self.backbone(input_ids=input_ids,
                                   attention_mask=attention_mask).last_hidden_state
        hidden = hidden.float()
        pooled = hidden[:, 0] if self.pooling == "cls" else masked_mean(hidden, attention_mask)
        return self.proj(pooled)


class BanglaBERTBaseline(HFEncoderBaseline):
    def __init__(self, model_name: str = "sagorsarker/bangla-bert-base", **kw):
        super().__init__(model_name, **kw)


class Gemma2Baseline(HFEncoderBaseline):
    """Decoder-only LLM used as an encoder (mean pooling). Needs its own tokenizer."""

    def __init__(self, model_name: str = "google/gemma-2-2b-it", **kw):
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        kw.setdefault("pooling", "mean")
        super().__init__(model_name, torch_dtype=dtype, **kw)
