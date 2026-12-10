"""
Evaluate a trained model on held-out sentence groups.

Queries    : every dialect sentence in the split (Standard→Standard excluded).
Candidates : every unique Standard sentence in the split.

Metrics
    pos_sim     mean cosine(query, its own Standard sentence)
    neg_sim     mean cosine(query, all other Standard sentences)
    gap         pos_sim - neg_sim
    recall@k    share of queries whose Standard sentence is in the top-k
    mrr         mean reciprocal rank of the correct Standard sentence
    per_dialect the same numbers for each dialect

Usage:
    python -m src.evaluate --run-dir runs/mamba3_triplet/seed42
    python -m src.evaluate --checkpoint path/to/best.pt --split val
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Callable

import torch

from src.data_preprocessing import DIALECTS
from src.dataset import DataBundle
from src.models import build_model, tokenizer_name
from src.tokenizer import get_tokenizer
from src.utils import get_device, save_json

EmbedFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@torch.no_grad()
def encode(embed_fn: EmbedFn, tokenizer, texts: list[str], max_seq_len: int,
           batch_size: int = 64, device="cpu") -> torch.Tensor:
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], max_length=max_seq_len, padding="max_length",
                        truncation=True, return_tensors="pt")
        emb = embed_fn(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        out.append(torch.nn.functional.normalize(emb.float(), dim=-1).cpu())
    return torch.cat(out)


def _metrics(sim: torch.Tensor, target: torch.Tensor, ks=(1, 5, 10)) -> dict:
    n, m = sim.shape
    pos = sim[torch.arange(n), target]
    rank = (sim > pos.unsqueeze(1)).sum(1) + 1                    # 1 = best
    neg_mask = torch.ones_like(sim, dtype=torch.bool)
    neg_mask[torch.arange(n), target] = False
    neg = (sim * neg_mask).sum(1) / neg_mask.sum(1).clamp(min=1)
    out = {
        "n_queries": n,
        "n_candidates": m,
        "pos_sim": pos.mean().item(),
        "neg_sim": neg.mean().item(),
        "gap": (pos - neg).mean().item(),
        "mrr": (1.0 / rank.float()).mean().item(),
    }
    for k in ks:
        out[f"recall@{k}"] = (rank <= k).float().mean().item()
    return out


def evaluate_split(embed_fn: EmbedFn, data: DataBundle, split: str = "test",
                   batch_size: int = 64, device="cpu") -> dict:
    groups = data.groups(split)
    samples = [s for s in data.samples(split) if s["dialect"] != "standard"]
    if not samples:
        raise ValueError(f"No dialect sentences in the '{split}' split")

    cand_texts = groups["standard"].tolist()
    cand_index = {gid: i for i, gid in enumerate(groups["group_id"].tolist())}
    target = torch.tensor([cand_index[s["group_id"]] for s in samples])

    q = encode(embed_fn, data.tokenizer, [s["text"] for s in samples], data.max_seq_len,
               batch_size, device)
    c = encode(embed_fn, data.tokenizer, cand_texts, data.max_seq_len, batch_size, device)
    sim = q @ c.T

    result = _metrics(sim, target)
    by_dialect = defaultdict(list)
    for i, s in enumerate(samples):
        by_dialect[s["dialect"]].append(i)
    result["per_dialect"] = {
        d: _metrics(sim[idx], target[idx]) for d in DIALECTS[1:]
        if (idx := by_dialect.get(d))
    }
    by_source = defaultdict(list)
    for i, s in enumerate(samples):
        by_source[s.get("source", "unknown")].append(i)
    if len(by_source) > 1:
        result["per_source"] = {src: _metrics(sim[idx], target[idx]) for src, idx in by_source.items()}
    return result


def load_checkpoint(path: str, device="cpu"):
    """Rebuild model + tokenizer from a checkpoint written by src.train."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    tokenizer = get_tokenizer(ckpt["tokenizer"])
    model = build_model(cfg["model"], vocab_size=ckpt["vocab_size"],
                        pad_token_id=ckpt["pad_token_id"])
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if unexpected or any(not k.startswith("backbone.") for k in missing):
        raise RuntimeError(f"Checkpoint/model mismatch. missing={missing} unexpected={unexpected}")
    return model.to(device).eval(), tokenizer, cfg, ckpt


def format_report(m: dict, title: str = "") -> str:
    lines = [f"── {title} " + "─" * max(0, 50 - len(title))] if title else []
    lines.append(f"  queries / candidates : {m['n_queries']} / {m['n_candidates']}")
    lines.append(f"  pos / neg / gap      : {m['pos_sim']:.4f} / {m['neg_sim']:.4f} / {m['gap']:.4f}")
    lines.append(f"  R@1 / R@5 / R@10     : {m['recall@1']:.4f} / {m['recall@5']:.4f} / {m['recall@10']:.4f}")
    lines.append(f"  MRR                  : {m['mrr']:.4f}")
    if "per_dialect" in m:
        lines.append(f"  {'dialect':<12}{'n':>5}{'pos':>8}{'R@1':>8}{'MRR':>8}")
        for d, v in sorted(m["per_dialect"].items(), key=lambda kv: -kv[1]["mrr"]):
            lines.append(f"  {d:<12}{v['n_queries']:>5}{v['pos_sim']:>8.3f}"
                         f"{v['recall@1']:>8.3f}{v['mrr']:>8.3f}")
    for src, v in m.get("per_source", {}).items():
        lines.append(f"  source {src}: n={v['n_queries']} R@1={v['recall@1']:.3f} MRR={v['mrr']:.3f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run-dir", help="run directory containing best.pt")
    ap.add_argument("--checkpoint", help="explicit checkpoint path")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    ckpt_path = args.checkpoint or str(Path(args.run_dir) / "best.pt")
    device = get_device(args.device)
    model, tokenizer, cfg, _ = load_checkpoint(ckpt_path, device)
    data = DataBundle(cfg["data"], tokenizer)
    metrics = evaluate_split(model, data, args.split, device=device)
    print(format_report(metrics, f"{args.split} — {ckpt_path}"))
    out = Path(ckpt_path).parent / f"{args.split}_metrics.json"
    save_json(metrics, out)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
