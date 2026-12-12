# Efficient Dialect-Aware Bangla Sentence Embeddings with State Space Models

Sentence embeddings for **Standard Bangla and seven regional dialects** —
Rajshahi, Sylheti, Chittagong, Rangpur, Mymensingh, Barishal and Rakhain —
built on **Mamba-family state space models (SSMs)** and trained with
contrastive learning, then compressed (knowledge distillation + INT8) for
**offline edge deployment**.

A dialect sentence and its Standard Bangla equivalent are mapped close
together; unrelated sentences are pushed apart. The model can then retrieve
the Standard form of a dialect sentence, compare dialects, or serve as a
lightweight dialect-robust encoder on CPU-only devices.

*Edge Intelligence Lab · Supervisor: Shah Nawaz Haider*

---

## Highlights

- **Three SSM encoders, one codebase** — Mamba-1 (selective scan), Mamba-2
  (SSD) and a Mamba-3-style layer (trapezoidal discretisation, complex
  transitions via data-dependent RoPE, BC-norm), each tested against its exact
  sequential recurrence (`tests/test_ssm.py`). Pure PyTorch: runs on CPU, T4,
  A100 and Apple Silicon; optional `mamba-ssm` CUDA kernels.
- **Leak-free evaluation** — splits are made over sentence groups, so no
  sentence seen in training appears in validation or test in any dialect.
  Retrieval metrics (Recall@K, MRR) over all held-out Standard sentences.
- **Fair baselines** — frozen BanglaBERT and Gemma-2 encoders with the same
  projection head, loss, data and metrics; each uses its own tokenizer.
- **Edge pipeline** — distillation into a smaller student, INT8 quantisation
  (Linear + embedding table), ONNX export, CPU / container / Core ML benchmarks.
- **Reproducible** — every run saves its resolved config, data summary,
  training history, checkpoint and test metrics; multi-seed runner and
  mean ± std aggregation included.

## Repository layout

```
├── configs/
│   ├── base.yaml                 # shared defaults
│   └── experiments/              # one small file per experiment (inherits base.yaml)
├── data/
│   ├── README.md                 # data format + how to add new files
│   ├── raw/parallel/   human-written pairs
│   └── raw/novels/     machine-reconstructed (train only)
├── src/
│   ├── data_preprocessing.py     # loading, header matching, cleaning, grouping
│   ├── dataset.py                # leak-free group split, PyTorch datasets
│   ├── models/
│   │   ├── ssm.py                # Mamba-1 / Mamba-2 / Mamba-3 mixers + residual block
│   │   ├── encoder.py            # SSM sentence encoder + projection head
│   │   ├── baselines.py          # BanglaBERT / Gemma-2 baselines
│   │   ├── losses.py             # NT-Xent, Triplet (with same-sentence masking)
│   │   └── factory.py            # config → model, tokenizer selection
│   ├── train.py                  # training (+ optional distillation)
│   ├── evaluate.py               # retrieval + similarity metrics
│   ├── export.py                 # INT8 + ONNX export with quality check
│   └── distill.py                # alias for distillation runs
├── deployment/
│   ├── benchmark_onnx.py         # CPU latency / memory benchmark
│   ├── run_docker_benchmarks.sh  # resource-limited container profiles
│   └── coreml_benchmark.py       # Apple Silicon (CPU / GPU / Neural Engine)
├── scripts/
│   ├── run_experiments.sh        # all experiments × seeds
│   └── aggregate_results.py      # mean ± std tables → results/summary.md
├── kaggle/                       # ready-to-run Kaggle notebooks (+ guide)
├── tokenizers/                   # Bangla–English SentencePiece BPE (32k)
├── tests/                        # pytest: SSM correctness, leakage, losses
└── results/                      # aggregated tables (+ legacy results, see below)
```

## Setup

```bash
git clone https://github.com/Tariqul-stack/bangla-dialect-embedding-model.git
cd bangla-dialect-embedding-model
pip install -r requirements.txt
python -m pytest tests -q          # ~5 s, CPU
```

On Kaggle, use the notebooks in [`kaggle/`](kaggle/README.md) — they clone the
repository, copy the private data files, resume unfinished runs and save
`runs/` + `results/` as notebook output.

## Usage

### Train

```bash
python -m src.train --config configs/experiments/mamba3_ntxent.yaml --seed 42
# override any value
python -m src.train --config configs/experiments/mamba2_ntxent.yaml --seed 43 \
    --set training.epochs=20 model.d_model=256 model.n_layers=4
```

Outputs go to `runs/<experiment>/seed<seed>/`: `config.yaml`,
`data_summary.json`, `history.json`, `best.pt`, `test_metrics.json`. The best
epoch is chosen by **validation MRR**; the test split is used once, at the end.

| Config | Model | Loss |
|---|---|---|
| `mamba3_ntxent` | Mamba-3-style encoder (main model) | NT-Xent |
| `mamba2_ntxent` | Mamba-2 encoder | NT-Xent |
| `mamba1_ntxent` | Mamba-1 encoder | NT-Xent |
| `mamba3_triplet` | Mamba-3-style encoder | Triplet (loss ablation) |
| `banglabert_ntxent` | frozen BanglaBERT (fp16) + head | NT-Xent |
| `gemma2_ntxent` | frozen Gemma-2-2B-it + head (gated, needs `HF_TOKEN`) | NT-Xent |
| `mamba3_ntxent_human_only` | Mamba-3-style, no novel data (data ablation) | NT-Xent |
| `mamba3_ntxent_spm` | Mamba-3-style with the Bangla–English SentencePiece tokenizer (tokenizer ablation) | NT-Xent |
| `student_kd` | small Mamba-3 student, distilled from a teacher | Triplet + MSE |

### All experiments, several seeds

```bash
bash scripts/run_experiments.sh                     # seeds 42 43 44
SEEDS="42 43 44 45 46" bash scripts/run_experiments.sh mamba3_ntxent
python scripts/aggregate_results.py                 # → results/summary.md, summary.csv
```

### Evaluate

```bash
python -m src.evaluate --run-dir runs/mamba3_ntxent/seed42 --split test
```

**Protocol.** Queries are the dialect sentences of the held-out split
(Standard→Standard pairs are excluded); candidates are all Standard
sentences of that split. Reported: Recall@1/5/10, MRR, mean cosine to the
correct Standard sentence (`pos_sim`), mean cosine to all others
(`neg_sim`), their difference (`gap`), and the same per dialect.

### Distil, compress, export

```bash
python -m src.train --config configs/experiments/student_kd.yaml --seed 42 \
    --set distillation.teacher_checkpoint=runs/mamba3_ntxent/seed42/best.pt
python -m src.export --run-dir runs/student_kd/seed42
```

`src.export` writes FP32/INT8 PyTorch and ONNX files and re-evaluates every
variant on the test split (`export/export_report.json`), so size reductions
are always reported next to their quality cost.

### Benchmark

```bash
python deployment/benchmark_onnx.py --models runs/student_kd/seed42/export/*.onnx \
    --threads 4 --label macbook-m1 --out results/benchmarks/local.json
bash deployment/run_docker_benchmarks.sh runs/student_kd/seed42/export
python deployment/coreml_benchmark.py --run-dir runs/student_kd/seed42     # macOS
```

Container profiles limit CPU time and memory on the host CPU; they are
**resource-constrained simulations, not emulations of ARM hardware**. Report
physical-device numbers (e.g. Raspberry Pi 5) separately when available.

## Data

```
data/
├── raw/
│   ├── parallel/   human-written pairs → train / val / test
│   └── novels/     machine-reconstructed Chittagonian → train only
└── sources/        raw OCR text of the novels (not used for training)
```

| File | Dialect(s) | Pairs* | Use | In git |
|---|---|---|---|---|
| `parallel/local_language_dataset.xlsx` | 7 dialects (lab corpus) | 4,251 | all splits | yes |
| `parallel/chittagong_v2.xlsx` | Chittagong | 4,009 | all splits | no |
| `parallel/std_to_rangpur.xlsx` | Rangpur | 2,299 new | all splits | no |
| `parallel/std_to_sylhet_anubhuti.xlsx` | Sylheti (ANUBHUTI) | 1,327 | all splits | no |
| `parallel/std_to_barishal.csv` | Barishal | 3,320 new | all splits | no |
| `novels/*_chittagong.*` — Anowara, Chatim, Feroza Begum, Padma Nadir Majhi, Titas | Chittagong | 14,796 | **train only** | no |

\*after cleaning, de-duplication across files, and removal of dialect
sentences identical to their Standard sentence: 28,476 unique Standard
sentences, 29,978 dialect sentences in total.

The novel data is produced by a lexical-substitution + reconstruction
pipeline over OCR'd books, so it is noisier than human data; it is used for
training only, and validation/test contain human-written pairs only
(1,449 / 1,488 pairs). `mamba3_ntxent_human_only` trains without it on the
same val/test set, to measure whether it helps.

Only the lab corpus is published in this repository; keep the other files
locally or in a private Kaggle dataset. Adding data: see
[`data/README.md`](data/README.md).

## Results

Final results (mean ± std over seeds) will be written to
`results/summary.md` by `scripts/aggregate_results.py`.

**First full runs (seed 42, 30 epochs, Kaggle T4, December 2026)** — test split:

| Run | Loss | R@1 | MRR |
|---|---|---|---|
| mamba3 | Triplet | 0.229 | 0.336 |
| mamba2 | Triplet | 0.212 | 0.325 |
| mamba3, human data only | Triplet | 0.308 | 0.420 |
| mamba3, SentencePiece tokenizer | Triplet | 0.182 | 0.294 |
| **mamba3** | **NT-Xent** | **0.852** | **0.884** |

NT-Xent (all in-batch negatives) is far better than the triplet loss (one
random negative), so NT-Xent is the default loss and triplet is kept as the
loss ablation. Single seed — to be confirmed over three seeds.

Results produced before December 2026 are kept in
[`results/legacy_results_2026.md`](results/legacy_results_2026.md) for the
record. **They are not valid** (sample-level split leakage, identical
Mamba-1/Mamba-2 layers, wrong Gemma tokenizer, among others) and should not be
cited.

## Known limitations

- BanglaBERT's WordPiece vocabulary was built for Standard Bangla; dialect-
  specific spellings (especially Rakhain) are split into many sub-words.
- The corpus is small and unbalanced across dialects (Rakhain: 185 sentences).
- SSM layers are causal (left-to-right); a bidirectional variant is future work.
- The Mamba-3 layer follows the paper's three core ideas but keeps the short
  convolution and omits MIMO, for a controlled comparison with Mamba-2.

## Changelog

**December 2026 — methodology fixes (all earlier results invalidated)**
- Sentence-group split; Standard→Standard self-pairs removed from evaluation
  (and from training by default).
- Rewrote Mamba-1/2/3 layers; previous Mamba-1 and Mamba-2 fallbacks were
  identical, and their scan was numerically unstable.
- Same-sentence false negatives masked in NT-Xent and Triplet losses.
- Recall@K over unique Standard sentences.
- Each baseline uses its own tokenizer; frozen backbones are not stored in
  checkpoints.
- INT8 export now quantises the embedding table; sizes exclude optimizer state.
- Config inheritance, per-run output folders, multi-seed runner, tests.

## License

To be decided.
