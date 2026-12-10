"""
Contrastive objectives for (dialect sentence, standard Bangla sentence) pairs.

Both losses accept an optional ``group_ids`` tensor: the id of the standard
sentence each pair belongs to. Two samples in one batch can be different
dialect versions of the *same* sentence; without the group ids they would be
pushed apart as if they were negatives ("false negatives"). With the ids,
same-sentence entries are excluded from the negative set.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class NTXentLoss(nn.Module):
    """
    Symmetric NT-Xent / InfoNCE (Chen et al., SimCLR, ICML 2020).

    For anchors z1 and positives z2 (both L2-normalised, shape (B, D)) every
    other entry of the 2B batch is a negative, except entries that share the
    anchor's group id.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2, group_ids: torch.Tensor | None = None):
        B = z1.size(0)
        z = torch.cat([z1, z2], dim=0)
        sim = z @ z.T / self.temperature                          # (2B, 2B)

        idx = torch.arange(2 * B, device=z.device)
        pos = torch.cat([idx[B:], idx[:B]])                       # partner index
        invalid = torch.eye(2 * B, dtype=torch.bool, device=z.device)
        if group_ids is not None:
            g = torch.cat([group_ids, group_ids])
            same = g.unsqueeze(0) == g.unsqueeze(1)
            same[idx, pos] = False                                # keep the real positive
            invalid |= same
        sim = sim.masked_fill(invalid, float("-inf"))
        return F.cross_entropy(sim, pos)


class TripletLoss(nn.Module):
    """
    Cosine-distance triplet loss (Schroff et al., FaceNet, CVPR 2015):
        max(0, d(a, p) - d(a, n) + margin),   d = 1 - cos

    The negative for each anchor is a random positive from the batch that
    belongs to a *different* sentence (never the anchor's own pair).
    """

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, group_ids: torch.Tensor | None = None):
        B = anchor.size(0)
        if group_ids is None:
            group_ids = torch.arange(B, device=anchor.device)
        valid = group_ids.unsqueeze(0) != group_ids.unsqueeze(1)  # (B, B)
        has_neg = valid.any(dim=1)
        if not has_neg.any():
            return anchor.sum() * 0.0

        scores = torch.rand(B, B, device=anchor.device).masked_fill(~valid, -1.0)
        neg_idx = scores.argmax(dim=1)

        pos_dist = 1 - (anchor * positive).sum(-1)
        neg_dist = 1 - (anchor * positive[neg_idx]).sum(-1)
        loss = F.relu(pos_dist - neg_dist + self.margin)
        return loss[has_neg].mean()


def build_loss(cfg: dict) -> nn.Module:
    name = cfg.get("loss", "nt_xent")
    if name == "nt_xent":
        return NTXentLoss(temperature=cfg.get("temperature", 0.07))
    if name == "triplet":
        return TripletLoss(margin=cfg.get("margin", 1.0))
    raise ValueError(f"Unknown loss '{name}' (use 'nt_xent' or 'triplet')")


# Backwards-compatible name
ContrastiveLoss = NTXentLoss
