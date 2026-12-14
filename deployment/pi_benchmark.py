"""
Edge benchmark for exported ONNX models (written for a Raspberry Pi 5, runs on any Linux/macOS CPU).

For every model × thread count it measures, over a fixed time window:
  * latency (mean / p50 / p95 / p99 ms, batch 1, sequence length 128)
  * memory added by loading and running the model (RSS)
  * board power from the Pi 5 PMIC (`vcgencmd pmic_read_adc`), sampled in the background,
    and the energy per embedding (mean power × window / embeddings computed)
  * SoC temperature at start / end / max and whether the board throttled
  * optional correctness: cosine similarity to reference embeddings computed on the training machine

Needs only numpy, onnxruntime and psutil.

    python deployment/pi_benchmark.py \
        --models models/*.onnx --threads 1 2 4 --duration 60 \
        --reference models/reference.npz --out results/pi5.json

Power notes. The PMIC reports the rails of the board (SoC, RAM, IO), not what the USB-C
adapter delivers, so it is lower than a USB power meter. Record the meter (e.g. ALIENTEK C0)
by hand for the same runs and report both. Energy above idle subtracts the idle power
measured at the start (`--idle-seconds`).
"""

import argparse
import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import onnxruntime as ort
import psutil

VCGENCMD = shutil.which("vcgencmd")
_RAIL = re.compile(r"^\s*(\S+)_([AV])\s+(?:current|volt)\(\d+\)=([0-9.]+)([AV])\s*$")


# ── Board sensors (Raspberry Pi; None elsewhere) ────────────────────────────────
def _vc(*args) -> str | None:
    if not VCGENCMD:
        return None
    try:
        return subprocess.run([VCGENCMD, *args], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def parse_pmic(text: str) -> float | None:
    """Sum of current × voltage over the rails that report both (watts)."""
    amps, volts = {}, {}
    for line in text.splitlines():
        m = _RAIL.match(line)
        if m:
            name, kind, value = m.group(1), m.group(2), float(m.group(3))
            (amps if kind == "A" else volts)[name] = value
    rails = set(amps) & set(volts)
    return sum(amps[r] * volts[r] for r in rails) if rails else None


def power_w() -> float | None:
    out = _vc("pmic_read_adc")
    return parse_pmic(out) if out else None


def temp_c() -> float | None:
    out = _vc("measure_temp")
    if out:
        m = re.search(r"([0-9.]+)", out)
        return float(m.group(1)) if m else None
    try:                                     # generic Linux fallback
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read()) / 1000
    except OSError:
        return None


def throttled() -> str | None:
    out = _vc("get_throttled")
    return out.strip().split("=")[-1] if out else None


class Sampler:
    """Samples power and temperature in a background thread."""

    def __init__(self, interval: float):
        self.interval, self.power, self.temp = interval, [], []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            p, t = power_w(), temp_c()
            if p is not None:
                self.power.append(p)
            if t is not None:
                self.temp.append(t)
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


# ── Benchmark ──────────────────────────────────────────────────────────────────
def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1e6


def load(path: str, threads: int):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def check_reference(sess, ref) -> dict:
    """Cosine similarity between this model's embeddings and the reference ones."""
    out = sess.run(None, {"input_ids": ref["input_ids"], "attention_mask": ref["attention_mask"]})[0]
    a = out / np.linalg.norm(out, axis=1, keepdims=True)
    b = ref["embeddings"] / np.linalg.norm(ref["embeddings"], axis=1, keepdims=True)
    cos = (a * b).sum(1)
    return {"ref_n": int(len(cos)), "ref_cos_mean": round(float(cos.mean()), 5),
            "ref_cos_min": round(float(cos.min()), 5)}


def bench(path: str, threads: int, duration: float, warmup: int, interval: float,
          idle_w: float | None, ref) -> dict:
    base = rss_mb()
    sess = load(path, threads)
    seq_len = sess.get_inputs()[0].shape[1]
    rng = np.random.default_rng(0)
    feed = {"input_ids": rng.integers(1, 1000, (1, seq_len)).astype(np.int64),
            "attention_mask": np.ones((1, seq_len), dtype=np.int64)}
    for _ in range(warmup):
        sess.run(None, feed)

    temp_start, times = temp_c(), []
    with Sampler(interval) as s:
        t_end = time.perf_counter() + duration
        while time.perf_counter() < t_end:
            t = time.perf_counter()
            sess.run(None, feed)
            times.append((time.perf_counter() - t) * 1000)
    t = np.array(times)
    window_s = t.sum() / 1000

    row = {
        "model": os.path.basename(path), "size_mb": round(os.path.getsize(path) / 1e6, 2),
        "threads": threads, "seq_len": seq_len, "n": len(t), "seconds": round(window_s, 1),
        "mean_ms": round(float(t.mean()), 2), "p50_ms": round(float(np.percentile(t, 50)), 2),
        "p95_ms": round(float(np.percentile(t, 95)), 2), "p99_ms": round(float(np.percentile(t, 99)), 2),
        "per_s": round(1000 / float(t.mean()), 1),
        "rss_mb": round(rss_mb() - base, 1),
        "temp_start_c": temp_start, "temp_end_c": temp_c(),
        "temp_max_c": max(s.temp) if s.temp else None,
        "throttled": throttled(),
    }
    if s.power:
        p = float(np.mean(s.power))
        row.update(power_w=round(p, 3), power_samples=len(s.power),
                   mj_per_embedding=round(1000 * p * window_s / len(t), 2))
        if idle_w is not None:
            row["mj_per_embedding_above_idle"] = round(1000 * (p - idle_w) * window_s / len(t), 2)
    if ref is not None:
        row.update(check_reference(sess, ref))
    return row


def wait_cool(target_c: float | None, max_wait: float):
    """Pause until the SoC is back near its starting temperature (fair comparison)."""
    if target_c is None:
        return
    t0 = time.time()
    while time.time() - t0 < max_wait:
        t = temp_c()
        if t is None or t <= target_c + 2:
            return
        time.sleep(5)


def system_info() -> dict:
    info = {"machine": platform.machine(), "system": platform.system(), "python": platform.python_version(),
            "onnxruntime": ort.__version__, "cpu_count": os.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 1e9, 1)}
    try:
        with open("/proc/device-tree/model") as f:
            info["board"] = f.read().strip("\x00\n")
    except OSError:
        pass
    freq = _vc("measure_clock", "arm")
    if freq:
        info["arm_hz"] = int(freq.strip().split("=")[-1])
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="ONNX files")
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--duration", type=float, default=60, help="seconds of timed inference per run")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--interval", type=float, default=0.5, help="power/temperature sampling period (s)")
    ap.add_argument("--idle-seconds", type=float, default=30, help="idle power measurement before the runs")
    ap.add_argument("--cooldown", type=float, default=120, help="max seconds to wait for the SoC to cool")
    ap.add_argument("--reference", help="reference.npz from deployment/make_reference.py")
    ap.add_argument("--label", default=platform.node())
    ap.add_argument("--out", default="results/edge_benchmark.json")
    ap.add_argument("--_single", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--_idle-w", type=float, help=argparse.SUPPRESS)
    args = ap.parse_args()

    ref = dict(np.load(args.reference)) if args.reference else None
    if args._single:                     # child: one model × one thread count, JSON row to stdout
        print(json.dumps(bench(args.models[0], args.threads[0], args.duration, args.warmup,
                               args.interval, args._idle_w, ref)))
        return
    info = system_info()
    print(json.dumps(info))
    if not VCGENCMD:
        print("vcgencmd not found: no power / throttling numbers (not a Raspberry Pi?)")

    idle_w, idle_temp = None, temp_c()
    if VCGENCMD and args.idle_seconds > 0:
        print(f"Measuring idle power for {args.idle_seconds:.0f} s — keep the board idle …", flush=True)
        with Sampler(args.interval) as s:
            time.sleep(args.idle_seconds)
        idle_w = round(float(np.mean(s.power)), 3) if s.power else None
        idle_temp = float(np.mean(s.temp)) if s.temp else idle_temp
        print(f"idle {idle_w} W, {idle_temp} °C")

    rows = []
    for path in args.models:
        for th in args.threads:
            wait_cool(idle_temp, args.cooldown)
            # fresh process per run → the memory number belongs to this model alone
            cmd = [sys.executable, os.path.abspath(__file__), "--_single", "--models", path,
                   "--threads", str(th), "--duration", str(args.duration), "--warmup", str(args.warmup),
                   "--interval", str(args.interval)]
            if args.reference:
                cmd += ["--reference", args.reference]
            if idle_w is not None:
                cmd += ["--_idle-w", str(idle_w)]
            r = json.loads(subprocess.check_output(cmd).decode().strip().splitlines()[-1])
            r["platform"] = args.label
            rows.append(r)
            print(f"{r['model']:<28} {th}t  mean {r['mean_ms']:8.2f} ms  p95 {r['p95_ms']:8.2f} ms  "
                  f"{r['per_s']:6.1f}/s  +RSS {r['rss_mb']:6.1f} MB"
                  + (f"  {r['power_w']:.2f} W  {r['mj_per_embedding']:.1f} mJ/emb" if "power_w" in r else "")
                  + (f"  {r['temp_max_c']} °C max" if r.get("temp_max_c") else "")
                  + (f"  cos {r['ref_cos_min']:.4f}" if "ref_cos_min" in r else ""), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"system": info, "idle_w": idle_w, "label": args.label, "runs": rows}, f, indent=2)
    with open(os.path.splitext(args.out)[0] + ".csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved → {args.out} (+ .csv)")


if __name__ == "__main__":
    sys.exit(main())
