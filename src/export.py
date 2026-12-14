"""
Compress and export a trained checkpoint for edge deployment.

Produces, in <run-dir>/export/:
    model_fp32.pt        FP32 weights only (no optimizer state)
    model_int8.pt        dynamic INT8: Linear layers + weight-only INT8 embedding table
    model_fp32.onnx      ONNX (fixed sequence length, dynamic batch)
    model_int8.onnx      ONNX Runtime dynamic INT8 quantisation of model_fp32.onnx
    export_report.json   sizes + test-set quality of every variant

Usage:
    python -m src.export --run-dir runs/student_kd/seed42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.dataset import DataBundle, PairDataset
from src.evaluate import evaluate_split, load_checkpoint
from src.utils import file_size_mb, save_json


def quantize_int8(model: torch.nn.Module, embeddings: bool = True) -> torch.nn.Module:
    """Dynamic INT8 for Linear + weight-only INT8 for nn.Embedding (the largest tensor).
    ``embeddings=False`` keeps embedding tables in FP32 (Hugging Face encoders: their
    quantised embedding lookup rejects the non-contiguous position ids)."""
    from torch.ao.quantization import (default_dynamic_qconfig,
                                       float_qparams_weight_only_qconfig, quantize_dynamic)
    qconfig = {torch.nn.Linear: default_dynamic_qconfig}
    if embeddings:
        qconfig[torch.nn.Embedding] = float_qparams_weight_only_qconfig
    return quantize_dynamic(model, qconfig_spec=qconfig, dtype=torch.qint8)


def export_onnx(model, path: Path, seq_len: int, vocab_size: int):
    ids = torch.randint(1, vocab_size, (1, seq_len))
    mask = torch.ones(1, seq_len, dtype=torch.long)
    torch.onnx.export(
        model, (ids, mask), str(path),
        input_names=["input_ids", "attention_mask"], output_names=["embeddings"],
        dynamic_axes={"input_ids": {0: "batch"}, "attention_mask": {0: "batch"},
                      "embeddings": {0: "batch"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )


class OnnxEmbedder:
    """Callable with the same signature as a model: (ids, mask) -> embeddings."""

    def __init__(self, path: Path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def __call__(self, ids, mask):
        out = self.sess.run(None, {"input_ids": ids.cpu().numpy().astype("int64"),
                                   "attention_mask": mask.cpu().numpy().astype("int64")})[0]
        return torch.from_numpy(out)


@torch.no_grad()
def save_reference(model, data, path: Path, n: int = 64):
    """Inputs + FP32 embeddings of n test sentences, to check a deployed model on another
    device (deployment/pi_benchmark.py --reference)."""
    import numpy as np
    ds = PairDataset(data.samples("test")[:n], data.tokenizer, data.max_seq_len)
    ids = torch.stack([ds[i]["input_ids"] for i in range(len(ds))])
    mask = torch.stack([ds[i]["attention_mask"] for i in range(len(ds))])
    emb = model(ids, mask)
    np.savez(path, input_ids=ids.numpy().astype("int64"), attention_mask=mask.numpy().astype("int64"),
             embeddings=emb.float().numpy())


def _summary(m: dict) -> dict:
    return {k: round(m[k], 4) for k in ("pos_sim", "gap", "recall@1", "recall@5", "mrr")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--skip-onnx", action="store_true")
    ap.add_argument("--reference-n", type=int, default=64,
                    help="test sentences saved to export/reference.npz for on-device checks")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out = run_dir / "export"
    out.mkdir(parents=True, exist_ok=True)

    model, tokenizer, cfg, ckpt = load_checkpoint(str(run_dir / "best.pt"), "cpu")
    if cfg["model"]["architecture"] not in ("mamba1", "mamba2", "mamba3", "banglabert"):
        raise SystemExit("Export is supported for the SSM models and the BanglaBERT baseline.")
    model = model.float()
    data = DataBundle(cfg["data"], tokenizer)
    seq_len = data.max_seq_len
    save_reference(model, data, out / "reference.npz", n=args.reference_n)

    report = {"checkpoint": str(run_dir / "best.pt"), "seq_len": seq_len,
              "params": ckpt.get("params"), "variants": {}}

    torch.save(model.state_dict(), out / "model_fp32.pt")
    report["variants"]["pytorch_fp32"] = {
        "file": "model_fp32.pt", "size_mb": round(file_size_mb(out / "model_fp32.pt"), 2),
        "test": _summary(evaluate_split(model, data, "test"))}

    qmodel = quantize_int8(model, embeddings=cfg["model"]["architecture"] != "banglabert")
    torch.save(qmodel.state_dict(), out / "model_int8.pt")
    report["variants"]["pytorch_int8"] = {
        "file": "model_int8.pt", "size_mb": round(file_size_mb(out / "model_int8.pt"), 2),
        "test": _summary(evaluate_split(qmodel, data, "test"))}

    if not args.skip_onnx:
        export_onnx(model, out / "model_fp32.onnx", seq_len, ckpt["vocab_size"])
        report["variants"]["onnx_fp32"] = {
            "file": "model_fp32.onnx", "size_mb": round(file_size_mb(out / "model_fp32.onnx"), 2),
            "test": _summary(evaluate_split(OnnxEmbedder(out / "model_fp32.onnx"), data, "test"))}

        import logging
        from onnxruntime.quantization import QuantType, quantize_dynamic
        logging.getLogger().setLevel(logging.ERROR)      # silence per-tensor shape warnings
        quantize_dynamic(str(out / "model_fp32.onnx"), str(out / "model_int8.onnx"),
                         weight_type=QuantType.QInt8)
        report["variants"]["onnx_int8"] = {
            "file": "model_int8.onnx", "size_mb": round(file_size_mb(out / "model_int8.onnx"), 2),
            "test": _summary(evaluate_split(OnnxEmbedder(out / "model_int8.onnx"), data, "test"))}

    save_json(report, out / "export_report.json")
    print(f"{'variant':<14}{'size MB':>9}{'gap':>8}{'R@1':>8}{'MRR':>8}")
    for name, v in report["variants"].items():
        t = v["test"]
        print(f"{name:<14}{v['size_mb']:>9.2f}{t['gap']:>8.4f}{t['recall@1']:>8.4f}{t['mrr']:>8.4f}")
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
