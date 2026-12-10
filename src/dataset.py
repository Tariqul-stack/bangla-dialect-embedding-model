"""
Leak-free train / val / test splits and PyTorch data loaders.

The split is made over *sentence groups* (one Standard sentence + all its
dialect versions), never over individual samples, so no sentence seen in
training appears in validation or test in any dialect.
"""

from __future__ import annotations

import random

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data_preprocessing import DIALECTS, corpus_stats, load_corpus, to_samples

DIALECT_LABEL_MAP = {d: i for i, d in enumerate(DIALECTS)}


def split_groups(corpus: pd.DataFrame, train_ratio: float, val_ratio: float, seed: int):
    """
    Split group ids into train / val / test.

    * Groups with at least one evaluation-eligible pair (from a file that is
      not ``train_only``) and Standard-only groups from evaluation-eligible
      files are split by the given ratios, separately, so every split gets the
      same share of each.
    * Groups that only come from train-only files go to train.
    """
    has_dialect = corpus[DIALECTS[1:]].map(len).sum(axis=1) > 0
    eligible = corpus["eval_eligible"]
    std_only_human = ~has_dialect & ~corpus["std_train_only"]
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for mask in (eligible, std_only_human):
        ids = corpus.loc[mask, "group_id"].tolist()
        rng.shuffle(ids)
        n_train = int(round(len(ids) * train_ratio))
        n_val = int(round(len(ids) * val_ratio))
        splits["train"] += ids[:n_train]
        splits["val"] += ids[n_train:n_train + n_val]
        splits["test"] += ids[n_train + n_val:]
    splits["train"] += corpus.loc[~eligible & ~std_only_human, "group_id"].tolist()
    return {k: set(v) for k, v in splits.items()}


class PairDataset(Dataset):
    """Each item: tokenised dialect text, tokenised standard text, labels."""

    def __init__(self, samples: list[dict], tokenizer, max_seq_len: int = 128):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.samples)

    def _encode(self, text):
        enc = self.tokenizer(text, max_length=self.max_seq_len, padding="max_length",
                             truncation=True, return_tensors="pt")
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)

    def __getitem__(self, idx):
        s = self.samples[idx]
        ids, mask = self._encode(s["text"])
        std_ids, std_mask = self._encode(s["standard"])
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "standard_ids": std_ids,
            "standard_attention_mask": std_mask,
            "dialect_label": torch.tensor(DIALECT_LABEL_MAP[s["dialect"]]),
            "group_id": torch.tensor(s["group_id"]),
        }


class DataBundle:
    """Holds the corpus, the split and helpers to build loaders."""

    def __init__(self, data_cfg: dict, tokenizer):
        self.cfg = data_cfg
        self.tokenizer = tokenizer
        self.corpus = load_corpus(data_cfg["files"], data_cfg.get("drop_identical_pairs", True))
        self.split = split_groups(self.corpus, data_cfg.get("train_ratio", 0.8),
                                  data_cfg.get("val_ratio", 0.1), data_cfg.get("split_seed", 42))
        self.max_seq_len = data_cfg.get("max_seq_len", 128)

    def groups(self, split: str) -> pd.DataFrame:
        return self.corpus[self.corpus["group_id"].isin(self.split[split])]

    def samples(self, split: str) -> list[dict]:
        include_std = split == "train" and self.cfg.get("include_standard_pairs", False)
        samples = to_samples(self.groups(split), include_standard_pairs=include_std)
        if split != "train":                       # val/test: human-written pairs only
            samples = [s for s in samples if not s["train_only"]]
        return samples

    def loader(self, split: str, batch_size: int, shuffle: bool = False, seed: int = 0):
        ds = PairDataset(self.samples(split), self.tokenizer, self.max_seq_len)
        g = torch.Generator().manual_seed(seed)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g,
                          num_workers=self.cfg.get("num_workers", 0),
                          drop_last=shuffle and len(ds) > batch_size)

    def summary(self) -> dict:
        out = {"corpus": corpus_stats(self.corpus)}
        for split in ("train", "val", "test"):
            samples = self.samples(split)
            by_source = {}
            for s in samples:
                by_source[s["source"]] = by_source.get(s["source"], 0) + 1
            out[split] = {"groups": len(self.split[split]), "pairs": len(samples),
                          "pairs_by_source": by_source}
        return out
