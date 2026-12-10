"""
Collect runs/*/seed*/test_metrics.json into mean ± std tables.

    python scripts/aggregate_results.py            # writes results/summary.md + summary.csv
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

METRICS = ["recall@1", "recall@5", "recall@10", "mrr", "pos_sim", "neg_sim", "gap"]
DIALECTS = ["rajshahi", "sylheti", "chittagong", "rangpur", "mymensingh", "barishal", "rakhain"]


def fmt(values):
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    runs = defaultdict(list)
    for f in sorted(Path(args.runs_dir).glob("*/seed*/test_metrics.json")):
        runs[f.parent.parent.name].append(json.loads(f.read_text()))
    if not runs:
        raise SystemExit(f"No test_metrics.json found under {args.runs_dir}/")

    lines = ["# Results (test split, mean ± std over seeds)", "",
             "| Experiment | Seeds | Params | " + " | ".join(METRICS) + " |",
             "|---|---|---|" + "---|" * len(METRICS)]
    csv = ["experiment,n_seeds,params," + ",".join(f"{m}_mean,{m}_std" for m in METRICS)]
    for exp, rs in sorted(runs.items()):
        params = rs[0].get("params", {}).get("total", "")
        cells = [fmt([r[m] for r in rs]) for m in METRICS]
        lines.append(f"| {exp} | {len(rs)} | {params:,} | " + " | ".join(cells) + " |")
        stats = []
        for m in METRICS:
            v = [r[m] for r in rs]
            stats += [f"{statistics.mean(v):.6f}", f"{statistics.stdev(v) if len(v) > 1 else 0:.6f}"]
        csv.append(f"{exp},{len(rs)},{params}," + ",".join(stats))

    lines += ["", "## Per-dialect Recall@1", "",
              "| Experiment | " + " | ".join(DIALECTS) + " |", "|---|" + "---|" * len(DIALECTS)]
    for exp, rs in sorted(runs.items()):
        cells = []
        for d in DIALECTS:
            v = [r["per_dialect"][d]["recall@1"] for r in rs if d in r.get("per_dialect", {})]
            cells.append(fmt(v) if v else "–")
        lines.append(f"| {exp} | " + " | ".join(cells) + " |")

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "summary.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
