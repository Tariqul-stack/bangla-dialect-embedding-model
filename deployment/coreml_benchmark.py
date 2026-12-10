"""
Convert an exported checkpoint to Core ML and benchmark it on Apple Silicon
(CPU only / CPU+GPU / CPU+GPU+Neural Engine). macOS only.

    pip install coremltools
    python deployment/coreml_benchmark.py --run-dir runs/student_kd/seed42
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import load_checkpoint  # noqa: E402


def main():
    import coremltools as ct

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--runs", type=int, default=200)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    model, _, _, ckpt = load_checkpoint(str(run_dir / "best.pt"), "cpu")
    ids = torch.randint(1, ckpt["vocab_size"], (1, args.seq_len))
    mask = torch.ones(1, args.seq_len, dtype=torch.long)
    traced = torch.jit.trace(model, (ids, mask))

    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="input_ids", shape=(1, args.seq_len), dtype=np.int32),
                ct.TensorType(name="attention_mask", shape=(1, args.seq_len), dtype=np.int32)],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS16,
    )
    out = run_dir / "export" / "model_fp16.mlpackage"
    out.parent.mkdir(exist_ok=True)
    ml.save(str(out))

    feed = {"input_ids": ids.numpy().astype(np.int32), "attention_mask": mask.numpy().astype(np.int32)}
    rows = []
    for name, unit in [("cpu", ct.ComputeUnit.CPU_ONLY), ("cpu+gpu", ct.ComputeUnit.CPU_AND_GPU),
                       ("all(ane)", ct.ComputeUnit.ALL)]:
        m = ct.models.MLModel(str(out), compute_units=unit)
        for _ in range(20):
            m.predict(feed)
        t = []
        for _ in range(args.runs):
            s = time.perf_counter()
            m.predict(feed)
            t.append((time.perf_counter() - s) * 1000)
        rows.append({"compute": name, "mean_ms": round(float(np.mean(t)), 2),
                     "p95_ms": round(float(np.percentile(t, 95)), 2)})
        print(rows[-1])

    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs) / 1e6
    with open(run_dir / "export" / "coreml_benchmark.json", "w") as f:
        json.dump({"size_mb": round(size, 2), "results": rows}, f, indent=2)


if __name__ == "__main__":
    main()
