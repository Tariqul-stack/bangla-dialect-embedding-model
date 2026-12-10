"""
CPU latency / memory benchmark for exported ONNX models.

Self-contained (needs only numpy, onnxruntime, psutil) so it can run inside a
resource-limited Docker container or on a Raspberry Pi.

    python deployment/benchmark_onnx.py --models runs/student_kd/seed42/export/*.onnx \
        --threads 4 --out results/bench_local.json --label local
"""

import argparse
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np
import onnxruntime as ort
import psutil


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1e6


def peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3   # bytes on macOS, KB on Linux


def bench(path: str, threads: int, runs: int, warmup: int, batch: int) -> dict:
    base = rss_mb()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    seq_len = sess.get_inputs()[0].shape[1]
    rng = np.random.default_rng(0)
    feed = {"input_ids": rng.integers(1, 1000, (batch, seq_len)).astype(np.int64),
            "attention_mask": np.ones((batch, seq_len), dtype=np.int64)}
    for _ in range(warmup):
        sess.run(None, feed)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, feed)
        times.append((time.perf_counter() - t) * 1000)
    t = np.array(times)
    return {
        "model": path, "size_mb": round(os.path.getsize(path) / 1e6, 2),
        "batch": batch, "seq_len": seq_len, "threads": threads, "runs": runs,
        "mean_ms": round(float(t.mean()), 2), "p50_ms": round(float(np.percentile(t, 50)), 2),
        "p95_ms": round(float(np.percentile(t, 95)), 2), "p99_ms": round(float(np.percentile(t, 99)), 2),
        "throughput_per_s": round(1000 * batch / float(t.mean()), 1),
        "session_rss_mb": round(rss_mb() - base, 1),      # memory added by loading + running the model
        "peak_rss_mb": round(peak_rss_mb(), 1),           # whole process peak
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--label", default="local")
    ap.add_argument("--out")
    ap.add_argument("--_single", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._single:                       # child process: one model, JSON to stdout
        print(json.dumps(bench(args.models[0], args.threads, args.runs, args.warmup, args.batch)))
        return

    rows = []
    for m in args.models:                  # fresh process per model → clean memory numbers
        cmd = [sys.executable, __file__, "--_single", "--models", m, "--threads", str(args.threads),
               "--runs", str(args.runs), "--warmup", str(args.warmup), "--batch", str(args.batch)]
        r = json.loads(subprocess.check_output(cmd).decode().strip().splitlines()[-1])
        r["platform"] = args.label
        rows.append(r)
        print(f"{r['platform']:<12}{r['model']:<22}{r['size_mb']:>8.1f} MB  mean {r['mean_ms']:>7.2f} ms"
              f"  p95 {r['p95_ms']:>7.2f} ms  +RSS {r['session_rss_mb']:>6.1f} MB")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
