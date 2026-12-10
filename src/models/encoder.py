"""
SSM sentence encoder for dialect-aware Bangla embeddings.

    token ids ─► token + positional embedding ─► N × SSMBlock ─► LayerNorm
              ─► masked mean pooling ─► projection head ─► L2-normalised embedding
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.ssm import SSMBlock


class ProjectionHead(nn.Module):
    """Linear → GELU → LayerNorm → Dropout → Linear → L2-normalise."""

    def __init__(self, in_dim: int, embed_dim: int, dropout: float = 0.1, hidden_mult: int = 2):
        super().__init__()
        hidden = in_dim * hidden_mult
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=-1)


def masked_mean(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.to(hidden.dtype).unsqueeze(-1)          # (B, L, 1)
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


class SSMEncoder(nn.Module):
    """
    Args:
        architecture : "mamba1" | "mamba2" | "mamba3"
        vocab_size   : tokenizer vocabulary size
        d_model      : hidden size
        n_layers     : number of SSM blocks
        embed_dim    : output embedding size
        d_state, d_conv, expand, headdim : SSM hyper-parameters
        dropout      : dropout rate
        max_seq_len  : size of the learned positional table
        pad_token_id : padding id (used when no attention mask is given)
        use_cuda_kernels : use mamba-ssm CUDA layers when available
    """

    def __init__(
        self,
        architecture: str = "mamba2",
        vocab_size: int = 101_975,
        d_model: int = 128,
        n_layers: int = 2,
        embed_dim: int = 128,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        pad_token_id: int = 0,
        use_cuda_kernels: bool = False,
    ):
        super().__init__()
        self.architecture = architecture
        self.pad_token_id = pad_token_id

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.emb_norm = nn.LayerNorm(d_model)
        self.emb_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            SSMBlock(architecture, d_model, d_state, d_conv, expand, headdim, dropout,
                     use_cuda_kernels)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.proj = ProjectionHead(d_model, embed_dim, dropout)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.token_emb.weight[self.pad_token_id].zero_()
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        if attention_mask is None:
            attention_mask = (input_ids != self.pad_token_id).long()
        L = input_ids.size(1)
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0)
        x = self.emb_dropout(self.emb_norm(self.token_emb(input_ids) + self.pos_emb(pos)))
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        return self.proj(masked_mean(x, attention_mask))


# Backwards-compatible name used in older notebooks.
BanglaDialectEmbeddingModel = SSMEncoder
