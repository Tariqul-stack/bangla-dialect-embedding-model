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
    last.pt             resume state after the latest epoch (removed when the run ends)

An interrupted run continues from last.pt when started again with the same
command (use --no-resume to start over).
    test_metrics.json   held-out test metrics of best.pt
"""

from __future__ import annotations

import argparse
import math
import random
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

import numpy as np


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


def _rng_state(loader) -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "loader": loader.generator.get_state() if loader.generator is not None else None}


def _set_rng_state(state: dict, loader):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        # The saved state may come from a machine with a different GPU count
        # (e.g. Kaggle T4 x2 -> Colab single T4): restore what fits.
        for i, s in enumerate(state["cuda"][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(s, i)
    if state.get("loader") is not None and loader.generator is not None:
        loader.generator.set_state(state["loader"])


def train(cfg: dict, run_dir: Path, resume: bool = True) -> dict:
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
    start_epoch, finished = 1, False

    # Resume from the last completed epoch (written after every epoch).
    last_path = run_dir / "last.pt"
    if resume and last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["config"] != cfg:
            raise ValueError(f"{last_path} was written with a different config. "
                             "Delete it (or use --no-resume) to start this run from scratch.")
        model.load_state_dict(state["model_state_dict"], strict=False)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        _set_rng_state(state["rng"], train_loader)
        best, best_epoch, bad_epochs = state["best"], state["best_epoch"], state["bad_epochs"]
        history, finished = state["history"], state.get("finished", False)
        start_epoch = state["epoch"] + 1
        print(f"Resuming from {last_path}: epoch {state['epoch']} done, "
              f"best {sel_metric} {best:.4f} at epoch {best_epoch}")

    for epoch in range(start_epoch, epochs + 1):
        if finished:
            break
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
                finished = True

        # Everything needed to continue after this epoch (atomic write).
        tmp = run_dir / "last.pt.tmp"
        torch.save({
            "config": cfg, "epoch": epoch, "finished": finished,
            "model_state_dict": _trainable_state(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "rng": _rng_state(train_loader),
            "best": best, "best_epoch": best_epoch, "bad_epochs": bad_epochs,
            "history": history,
        }, tmp)
        tmp.replace(last_path)
        if finished:
            break

    # Final held-out evaluation of the best checkpoint
    model, _, _, _ = load_checkpoint(str(run_dir / "best.pt"), device)
    test = evaluate_split(model, data, "test", device=device)
    test.update({"best_epoch": best_epoch, "params": params,
                 "experiment": cfg["experiment"]["name"], "seed": tcfg["seed"]})
    save_json(test, run_dir / "test_metrics.json")
    last_path.unlink(missing_ok=True)       # run complete; the resume state is no longer needed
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
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore last.pt and start the run from scratch")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    run_dir = Path(args.runs_dir) / cfg["experiment"]["name"] / f"seed{cfg['training']['seed']}"
    train(cfg, run_dir, resume=not args.no_resume)


if __name__ == "__main__":
    main()
