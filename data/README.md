# Data

## Format

One or more `.xlsx` or `.csv` files, **one row per Standard Bangla sentence**,
one column per dialect. Columns are matched by header name (any order;
missing dialects are fine). Recognised headers:

| Key | Accepted headers |
|---|---|
| standard (required) | শুদ্ধ বাংলা ভাষা · শুদ্ধ বাংলা · শুদ্ধ · প্রমিত · standard |
| rajshahi | রাজশাহী · রাজশাহি · rajshahi |
| sylheti | সিলেট · সিলেটি · sylheti |
| chittagong | চিটাগং · চট্টগ্রাম · চাটগাঁইয়া · chittagong |
| rangpur | রংপুর · rangpur |
| mymensingh | ময়মনসিংহ · mymensingh |
| barishal | বরিশাল · barishal · barisal |
| rakhain | রাখাইন · rakhain · rakhine |

Unrecognised non-empty columns are reported and ignored. To accept a new
header, add it to `HEADER_ALIASES` in `src/data_preprocessing.py`.

## Files whose headers don't name a dialect

Give the mapping explicitly in the config; only the listed columns are used:

```yaml
data:
  files:
    - path: data/raw/chatim_chittagong.xlsx
      columns:
        Original: standard
        Reconstructed: chittagong
```

## File options

```yaml
- path: data/raw/novels/*_chittagong.*   # path or glob
  columns: {Original: standard, Reconstructed: chittagong}
  train_only: true     # never used in val/test
  min_words: 3         # drop very short rows (titles, names)
```

## Adding a new file

1. Put human-written pairs in `data/raw/parallel/`, machine-generated ones in `data/raw/novels/` (or a new folder) with `train_only: true`.
2. List it in `configs/base.yaml`:

   ```yaml
   data:
     files:
       - data/raw/parallel/new_corpus_2026.xlsx
   ```

   (append it to the existing list; globs like `data/raw/parallel/*.xlsx` work too).
3. Check what was loaded:

   ```bash
   python -c "from src.dataset import DataBundle; from src.tokenizer import get_tokenizer; \
   from src.utils import load_config; import json; \
   c = load_config('configs/base.yaml'); \
   print(json.dumps(DataBundle(c['data'], get_tokenizer()).summary(), indent=1, ensure_ascii=False))"
   ```

Rows with the same Standard sentence — in one file or across files — are
merged into one sentence group, so duplicates never cross the train/test
boundary. Adding files changes the split, so re-run all experiments after
adding data.

## Cleaning

Text is NFC-normalised, reduced to the Bangla Unicode block (punctuation,
Latin letters and ASCII digits are removed), and common typing variants are
unified (`অ` + `া` → `আ`, repeated hasanta/nukta). See
`src/data_preprocessing.py`.
