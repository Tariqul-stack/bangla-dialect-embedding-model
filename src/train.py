"""
Train a dialect embedding model (optionally with knowledge distillation).

Examples
    python -m src.train --config configs/experiments/mamba3_triplet.yaml --seed 42
    python -m src.train --config configs/experiments/mamba2_ntxent.yaml --seed 7 \
        --set training.epochs=5 data.max_seq_len=64

Outputs (runs/<experiment>/seed<seed>/)
    config.yaml         resolved config
    data_summary.json   corpus + split sizes
    history.json        per-epoch losses and validation metrics
    best.pt             model weights (+ config) of the best validation epoch
    test_metrics.json   held-out test metrics of best.pt
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.dataset import DataBundle
from src.evaluate import evaluate_split, format_report, load_checkpoint
from src.models import build_loss, build_model, count_parameters, tokenizer_name
from src.tokenizer import get_tokenizer, vocab_size
from src.utils import get_device, load_config, save_json, save_yaml, set_seed


def _forward_pair(model, batch, device):
    a = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
    p = model(batch["standard_ids"].to(device), batch["standard_attention_mask"].to(device))
    return a, p


@torch.no_grad()
def _val_loss(model, loader, criterion, device):
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        a, p = _forward_pair(model, batch, device)
        total += criterion(a, p, batch["group_id"].to(device)).item()
        n += 1
    return total / max(n, 1)


def _trainable_state(model) -> dict:
    """Skip frozen pre-trained backbones (they are re-downloaded on load)."""
    state = model.state_dict()
    if getattr(model, "freeze", False):
        state = {k: v for k, v in state.items() if not k.startswith("backbone.")}
    return state


def train(cfg: dict, run_dir: Path) -> dict:
    tcfg, mcfg = cfg["training"], cfg["model"]
    set_seed(tcfg["seed"], tcfg.get("deterministic", False))
    device = get_device(tcfg.get("device", "auto"))
    run_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, run_dir / "config.yaml")

    tok_name = tokenizer_name(mcfg, cfg["tokenizer"]["name"])
    tokenizer = get_tokenizer(tok_name)
    data = DataBundle(cfg["data"], tokenizer)
    summary = data.summary()
    save_json(summary, run_dir / "data_summary.json")
    print(f"Device: {device} | tokenizer: {tok_name}")
    print(f"Data: {summary['corpus']['sentence_groups']} sentence groups, "
          f"pairs train/val/test = {summary['train']['pairs']}/{summary['val']['pairs']}/"
          f"{summary['test']['pairs']}")

    model = build_model(mcfg, vocab_size=vocab_size(tokenizer), pad_token_id=tokenizer.pad_token_id).to(device)
    params = count_parameters(model)
    print(f"Model: {mcfg['architecture']} | params {params['total']:,} "
          f"(trainable {params['trainable']:,})")

    # Optional knowledge distillation from a trained teacher
    teacher, kd = None, cfg.get("distillation") or {}
    if kd.get("teacher_checkpoint"):
        teacher, t_tok, _, _ = load_checkpoint(kd["teacher_checkpoint"], device)
        if t_tok.name_or_path != tokenizer.name_or_path:
            raise ValueError("Teacher and student must use the same tokenizer")
        teacher.requires_grad_(False)
        print(f"Distillation: teacher={kd['teacher_checkpoint']} alpha={kd.get('alpha', 0.5)}")

    criterion = build_loss(tcfg)
    train_loader = data.loader("train", tcfg["batch_size"], shuffle=True, seed=tcfg["seed"])
    val_loader = data.loader("val", tcfg["batch_size"])

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=tcfg["learning_rate"], weight_decay=tcfg.get("weight_decay", 0.01))
    epochs = tcfg["epochs"]
    total_steps = epochs * len(train_loader)
    warmup = int(tcfg.get("warmup_ratio", 0.0) * total_steps)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return tcfg.get("min_lr_ratio", 0.01) + (1 - tcfg.get("min_lr_ratio", 0.01)) * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    sel_metric = tcfg.get("selection_metric", "mrr")
    patience = tcfg.get("early_stopping_patience", 0)
    best, best_epoch, history, bad_epochs = -float("inf"), 0, [], 0

    for epoch in range(1, epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            gid = batch["group_id"].to(device)
            a, p = _forward_pair(model, batch, device)
            loss = criterion(a, p, gid)
            if teacher is not None:
                with torch.no_grad():
                    ta, tp = _forward_pair(teacher, batch, device)
                loss = loss + kd.get("alpha", 0.5) * (F.mse_loss(a, ta) + F.mse_loss(p, tp))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 1.0))
            optimizer.step()
            scheduler.step()
            running += loss.item()

        model.eval()
        val = evaluate_split(model, data, "val", device=device)
        val_loss = _val_loss(model, val_loader, criterion, device)
        row = {"epoch": epoch, "train_loss": running / len(train_loader), "val_loss": val_loss,
               "val_mrr": val["mrr"], "val_recall@1": val["recall@1"], "val_gap": val["gap"],
               "lr": scheduler.get_last_lr()[0], "seconds": round(time.time() - t0, 1)}
        history.append(row)
        save_json(history, run_dir / "history.json")

        score = val[sel_metric]
        improved = score > best
        print(f"Epoch {epoch:02d} | train {row['train_loss']:.4f} | val loss {val_loss:.4f} | "
              f"val MRR {val['mrr']:.4f} | R@1 {val['recall@1']:.4f} | {row['seconds']}s"
              + ("  ✓ best" if improved else ""))
        if improved:
            best, best_epoch, bad_epochs = score, epoch, 0
            torch.save({
                "model_state_dict": _trainable_state(model),
                "config": cfg,
                "tokenizer": tok_name,
                "vocab_size": vocab_size(tokenizer),
                "pad_token_id": tokenizer.pad_token_id,
                "epoch": epoch,
                "val_metrics": {k: v for k, v in val.items() if k != "per_dialect"},
                "params": params,
            }, run_dir / "best.pt")
        else:
            bad_epochs += 1
            if patience and bad_epochs >= patience:
                print(f"Early stopping: no improvement for {patience} epochs.")
                break

    # Final held-out evaluation of the best checkpoint
    model, _, _, _ = load_checkpoint(str(run_dir / "best.pt"), device)
    test = evaluate_split(model, data, "test", device=device)
    test.update({"best_epoch": best_epoch, "params": params,
                 "experiment": cfg["experiment"]["name"], "seed": tcfg["seed"]})
    save_json(test, run_dir / "test_metrics.json")
    print("\n" + format_report(test, f"TEST — {cfg['experiment']['name']} seed {tcfg['seed']} "
                                     f"(best epoch {best_epoch})"))
    return test


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, help="overrides training.seed")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. training.epochs=5")
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    run_dir = Path(args.runs_dir) / cfg["experiment"]["name"] / f"seed{cfg['training']['seed']}"
    train(cfg, run_dir)


if __name__ == "__main__":
    main()
