# Running on Kaggle

Two notebooks:

| Notebook | Does | GPU time |
|---|---|---|
| `01_train_experiments.ipynb` | all main experiments × seeds → `runs/`, `results/summary.md` | several sessions |
| `02_distill_export_benchmark.ipynb` | best teacher → student (3 seeds) → FP32/INT8 PyTorch + ONNX → CPU benchmark | one session |

Both clone this repository into `/tmp` (so code and private data are **not**
saved as notebook output) and write `runs/` and `results/` directly to
`/kaggle/working`, so finished runs survive a session that hits the 12-hour
limit.

## One-time setup

1. **Push the code** to GitHub (the notebooks clone `BRANCH`, default `main`).
2. **Create a private Kaggle dataset** (Datasets → New Dataset → *Private*)
   named e.g. `bangla-dialect-private-data`, and upload these files (folders
   are optional — files are found by name):

   ```
   parallel/chittagong_v2.xlsx
   parallel/std_to_rangpur.xlsx
   parallel/std_to_sylhet_anubhuti.xlsx
   parallel/std_to_barishal.csv
   novels/anowara_chittagong.csv
   novels/chatim_chittagong.xlsx
   novels/feroza_begum_chittagong.csv
   novels/padma_nadir_majhi_chittagong.csv
   novels/titas_chittagong.csv
   ```

   The lab corpus (`local_language_dataset.xlsx`) comes with the repository.

3. **Import the notebooks**: Kaggle → Code → New Notebook → File → Import
   Notebook → upload the `.ipynb`.

## Notebook 1 — training

1. Settings → Accelerator **GPU T4**, Internet **On**, keep the notebook **Private**.
2. Add Input → Your Datasets → `bangla-dialect-private-data`.
3. In the **Settings** cell choose `EXPERIMENTS` and `SEEDS`
   (session 1: `SEEDS = [42]`; later sessions: `[43, 44]`).
4. **Save Version → Save & Run All (Commit)** — it runs in the background,
   you can close the browser.
5. **Next session:** open the notebook, Add Input → *Notebook Output* → this
   notebook's previous version. Finished runs are copied in and skipped.
   Change `SEEDS` if needed and Save & Run All again.

When all runs are done, `results/summary.md` (mean ± std) and
`results/val_mrr_curves.png` are in the output.

## Notebook 2 — distillation, compression, benchmark

1. GPU T4, Internet On.
2. Add Input → the private dataset **and** the latest output of notebook 1.
3. Save & Run All.

Output: `runs/student_kd/…`, `export/` folders (FP32/INT8 PyTorch + ONNX with
re-evaluated test metrics), `results/compression.csv`,
`results/benchmarks/kaggle_cpu_{1,2,4}t.json` and `kaggle_cpu.csv`.

## Notes

- `TIME_BUDGET_H` (default 11 h) stops starting new runs near the session
  limit; a run that is cut off restarts from scratch next session.
- `mamba1_triplet` uses an exact sequential scan and is the slowest; it is
  last in the list.
- Gemma-2 is not in the default list (gated model, needs `HF_TOKEN` as a
  Kaggle secret and a lot of GPU memory).
- Never make a notebook public while the private dataset is attached to it.
