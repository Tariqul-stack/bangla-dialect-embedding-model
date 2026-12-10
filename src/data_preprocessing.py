"""
Load the parallel Bangla dialect corpus (one or more .xlsx / .csv files) into a
clean table of *sentence groups*: one row per Standard Bangla sentence, with
the dialect renderings of that sentence.

Columns are matched by header name (Bangla or English), so new files may use
a different column order or contain only some of the dialects.
"""

from __future__ import annotations

import glob
import re
import unicodedata
from pathlib import Path

import pandas as pd

DIALECTS = [
    "standard", "rajshahi", "sylheti", "chittagong",
    "rangpur", "mymensingh", "barishal", "rakhain",
]

# Header aliases (compared after normalising: NFC, no quotes/spaces, lower-case)
HEADER_ALIASES = {
    "standard":   ["শুদ্ধ বাংলা ভাষা", "শুদ্ধ বাংলা", "শুদ্ধ", "প্রমিত", "প্রমিত বাংলা", "standard", "standard bangla"],
    "rajshahi":   ["রাজশাহী", "রাজশাহি", "rajshahi"],
    "sylheti":    ["সিলেট", "সিলেটি", "sylhet", "sylheti"],
    "chittagong": ["চিটাগং", "চট্টগ্রাম", "চাটগাঁইয়া", "chittagong", "chattogram"],
    "rangpur":    ["রংপুর", "rangpur"],
    "mymensingh": ["ময়মনসিংহ", "mymensingh"],
    "barishal":   ["বরিশাল", "barishal", "barisal"],
    "rakhain":    ["রাখাইন", "rakhain", "rakhine"],
}


# ─────────────────────────────────────────────────────────────────────────────
# Text cleaning
# ─────────────────────────────────────────────────────────────────────────────
_NON_BANGLA = re.compile(r"[^ঀ-৿\s]")
_SPACES = re.compile(r"\s+")
_RUNAWAY_CHAR = re.compile(r"([^\u09E6-\u09EF\s])\1{2,}")
_RUNAWAY_UNIT = re.compile(r"([^\u09E6-\u09EF\s]{2})\1{2,}")


def clean_text(text) -> str:
    """NFC-normalise, keep only Bangla-block characters and whitespace."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _NON_BANGLA.sub("", text)
    return _SPACES.sub(" ", text).strip()


def normalize_bangla(text: str) -> str:
    """
    Fix common typing variants that render the same but tokenise differently:
      * "অ" + "া" (vowel sign aa)  → "আ"
      * repeated hasanta / nukta  → single
      * runaway repetition (a letter or a 2-character unit repeated 3+ times,
        e.g. "গেইসসসসসস", "থাহ্য্য্য্য") → one copy. Digits are left alone.
    """
    text = text.replace("অা", "আ")
    text = re.sub("্{2,}", "্", text)
    text = re.sub("়{2,}", "়", text)
    text = _RUNAWAY_CHAR.sub(r"\1", text)
    text = _RUNAWAY_UNIT.sub(r"\1", text)
    return text


def preprocess_pipeline(text) -> str:
    return normalize_bangla(clean_text(text))


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────
def _norm_header(h) -> str:
    h = unicodedata.normalize("NFC", str(h))
    return re.sub(r"[\s'\"`’‘]", "", h).lower()


_ALIAS_LOOKUP = {_norm_header(a): key for key, names in HEADER_ALIASES.items() for a in names}


def _read_table(path: str) -> pd.DataFrame:
    if path.lower().endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_excel(path)


def load_file(path: str, columns: dict | None = None, min_words: int = 0,
              max_length_ratio: float | None = None) -> pd.DataFrame:
    """
    Read one file and return a DataFrame with English dialect columns.

    ``columns`` optionally maps this file's headers to dialect keys, e.g.
    {"Original": "standard", "Reconstructed": "chittagong"} (header case and
    spacing are ignored). When given, only those columns are used; otherwise
    headers are matched via HEADER_ALIASES.
    ``min_words`` drops rows whose Standard sentence has fewer words
    (e.g. chapter titles and name-only lines in OCR'd books).
    ``max_length_ratio`` blanks dialect texts longer than
    ratio × len(standard) + 10 characters (run-away machine generation).
    """
    raw = _read_table(path)
    mapping = {}
    if columns:
        by_norm = {_norm_header(c): c for c in raw.columns}
        for col, key in columns.items():
            real = by_norm.get(_norm_header(col))
            if real is None:
                raise ValueError(f"{path}: column '{col}' not found. Headers: {list(raw.columns)}")
            if key not in DIALECTS:
                raise ValueError(f"{path}: '{key}' is not a dialect key {DIALECTS}")
            mapping[real] = key
    else:
        for col in raw.columns:
            key = _ALIAS_LOOKUP.get(_norm_header(col))
            if key and key not in mapping.values():
                mapping[col] = key
    if "standard" not in mapping.values():
        raise ValueError(
            f"{path}: no Standard Bangla column found. Headers: {list(raw.columns)}. "
            f"Add the header name to HEADER_ALIASES or give `columns:` in the config.")
    ignored = [c for c in raw.columns if c not in mapping and raw[c].notna().any()]
    if ignored:
        print(f"[data] {Path(path).name}: ignoring columns {ignored}")

    df = raw[list(mapping)].rename(columns=mapping)
    for d in DIALECTS:
        df[d] = df[d].map(preprocess_pipeline) if d in df else ""
    if min_words:
        df = df[df["standard"].str.split().str.len().fillna(0) >= min_words]
    if max_length_ratio:
        limit = df["standard"].str.len() * max_length_ratio + 10
        for d in DIALECTS[1:]:
            too_long = df[d].str.len() > limit
            if too_long.any():
                print(f"[data] {Path(path).name}: dropped {int(too_long.sum())} over-long {d} texts")
            df.loc[too_long, d] = ""
    df["source"] = Path(path).name
    return df[DIALECTS + ["source"]]


def resolve_files(files) -> list[tuple[str, dict]]:
    """
    ``files`` entries are either a path / glob string, or a dict with
        path:       path or glob (required)
        columns:    {header: dialect_key}
        train_only: true → pairs from this file are used for training only
        min_words:  drop rows whose Standard sentence is shorter
        max_length_ratio: drop dialect texts much longer than their Standard
    """
    if isinstance(files, (str, dict)):
        files = [files]
    out = []
    for entry in files:
        opts = dict(entry) if isinstance(entry, dict) else {"path": entry}
        pattern = opts.pop("path")
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No data file matches '{pattern}'")
        out.extend((m, opts) for m in matches)
    return out


def load_corpus(files, drop_identical: bool = True) -> pd.DataFrame:
    """
    Load and merge all files into one row per unique Standard sentence.
    Rows with the same Standard sentence (within or across files) are merged;
    each dialect column then holds a list of unique renderings.

    Extra columns:
        sources          {(dialect, text): file name}
        train_only       set of (dialect, text) pairs that come only from train-only files
        eval_eligible    True if the group has at least one pair usable for val/test
        std_train_only   True if the Standard sentence occurs only in train-only files

    ``drop_identical`` removes dialect renderings that are exactly the
    Standard sentence (trivial pairs with similarity 1 by construction).
    """
    resolved = resolve_files(files)
    frames, train_only_files = [], set()
    for path, opts in resolved:
        frames.append(load_file(path, opts.get("columns"), opts.get("min_words", 0),
                                opts.get("max_length_ratio")))
        if opts.get("train_only"):
            train_only_files.add(Path(path).name)
    df = pd.concat(frames, ignore_index=True)
    df = df[df["standard"] != ""]

    groups, n_identical = {}, 0
    for row in df.itertuples(index=False):
        g = groups.setdefault(row.standard, {**{d: [] for d in DIALECTS[1:]}, "sources": {},
                                             "std_sources": set()})
        g["std_sources"].add(row.source)
        for d in DIALECTS[1:]:
            text = getattr(row, d)
            if not text:
                continue
            if drop_identical and text == row.standard:
                n_identical += 1
                continue
            if text in g[d]:
                # prefer a human source over a train-only one for the same pair
                if g["sources"][(d, text)] in train_only_files and row.source not in train_only_files:
                    g["sources"][(d, text)] = row.source
                continue
            g[d].append(text)
            g["sources"][(d, text)] = row.source
    if n_identical:
        print(f"[data] dropped {n_identical} dialect sentences identical to their Standard sentence")

    rows = []
    for standard, g in groups.items():
        train_only = {k for k, src in g["sources"].items() if src in train_only_files}
        rows.append({
            "standard": standard,
            **{d: g[d] for d in DIALECTS[1:]},
            "sources": g["sources"],
            "train_only": train_only,
            "eval_eligible": len(g["sources"]) > len(train_only),
            "std_train_only": g["std_sources"] <= train_only_files,
            "standard_source": sorted(g["std_sources"])[0],
        })
    out = pd.DataFrame(rows)
    out.insert(0, "group_id", range(len(out)))
    return out


def corpus_stats(corpus: pd.DataFrame) -> dict:
    stats = {"sentence_groups": len(corpus)}
    n_dialect = corpus[DIALECTS[1:]].map(len)
    stats["groups_with_dialects"] = int((n_dialect.sum(axis=1) > 0).sum())
    stats["dialect_samples"] = {d: int(n_dialect[d].sum()) for d in DIALECTS[1:]}
    stats["total_dialect_samples"] = int(n_dialect.values.sum())
    per_source = {}
    for row in corpus.itertuples(index=False):
        for (d, _), src in row.sources.items():
            per_source.setdefault(src, {}).setdefault(d, 0)
            per_source[src][d] += 1
    stats["dialect_samples_by_source"] = per_source
    return stats


def to_samples(corpus: pd.DataFrame, include_standard_pairs: bool = False) -> list[dict]:
    """
    Flatten groups into (dialect text → standard text) training pairs.
    Standard → Standard self-pairs are trivial (similarity 1) and are only
    added when ``include_standard_pairs`` is True.
    """
    samples = []
    for row in corpus.itertuples(index=False):
        if include_standard_pairs:
            samples.append({"text": row.standard, "standard": row.standard, "dialect": "standard",
                            "group_id": row.group_id, "source": row.standard_source,
                            "train_only": False})
        for d in DIALECTS[1:]:
            for text in getattr(row, d):
                samples.append({"text": text, "standard": row.standard, "dialect": d,
                                "group_id": row.group_id, "source": row.sources[(d, text)],
                                "train_only": (d, text) in row.train_only})
    return samples
