# Tokenizers

## `bn_en_bpe.model` — Bangla–English SentencePiece BPE (32k)

Trained on all 4.76 M Bangla and English sentences of the BanglaNMT training
set (`csebuetnlp/BanglaNMT`), NFC-normalised, with:

```
model_type=bpe  vocab_size=32000  character_coverage=0.9999  byte_fallback=True
normalization_rule_name=identity  pad=0 unk=1 bos=2 eos=3
```

(Notebook: `Bn_En_Tokenizer.ipynb`.) BanglaNMT is released under
CC BY-NC-SA 4.0, so this tokenizer is for non-commercial research use.

Use it with an SSM model:

```bash
python -m src.train --config configs/experiments/mamba3_ntxent.yaml \
    --set tokenizer.name=tokenizers/bn_en_bpe.model
```

The pre-trained baselines (BanglaBERT, Gemma-2) always use their own tokenizers.

## Comparison with BanglaBERT's tokenizer (December 2026)

Intrinsic, on the project data (tokens per word, lower is better):
SentencePiece is better for Standard, Rajshahi, Rangpur, Barishal, Sylheti;
about equal for Mymensingh; worse for Chittagong (1.97 vs 1.86) and Rakhain
(2.83 vs 2.28). It never produces an unknown token (byte fallback).

Extrinsic pilot (Mamba-2, human-written data only, 5 epochs, seed 42, CPU):

| Tokenizer | Params | Test R@1 | Test MRR | s/epoch |
|---|---|---|---|---|
| BanglaBERT WordPiece (102k) | 13.4 M | **0.234** | **0.322** | 80 |
| Bangla–English SPM (32k) | **4.4 M** | 0.185 | 0.280 | **51** |

BanglaBERT's tokenizer stays the default; this one is kept as an ablation
(`configs/experiments/mamba3_ntxent_spm.yaml`). The pilot is short and
single-seed — confirm with the full 30-epoch, 3-seed runs.

Full run, seed 42, triplet loss (Dec 2026): test MRR 0.294 (SPM) vs 0.336
(BanglaBERT tokenizer) — same direction as the pilot.
