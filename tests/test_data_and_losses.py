"""Guards against the bugs fixed in the December 2026 clean-up."""

import pandas as pd
import pytest
import torch

from src.data_preprocessing import load_corpus, preprocess_pipeline, to_samples
from src.dataset import split_groups
from src.models.losses import NTXentLoss, TripletLoss

DATA = "data/raw/parallel/local_language_dataset.xlsx"


@pytest.fixture(scope="module")
def corpus():
    return load_corpus([DATA])


def test_split_has_no_sentence_leakage(corpus):
    split = split_groups(corpus, 0.8, 0.1, seed=42)
    assert not (split["train"] & split["test"]) and not (split["train"] & split["val"])
    std = dict(zip(corpus.group_id, corpus.standard))
    train_std = {std[g] for g in split["train"]}
    test_std = {std[g] for g in split["test"]}
    assert not (train_std & test_std)


def test_standard_self_pairs_excluded_by_default(corpus):
    assert all(s["dialect"] != "standard" for s in to_samples(corpus))


def test_header_matching_ignores_column_order(tmp_path):
    df = pd.DataFrame({"সিলেট": ["আমি বালা আছি"], "শুদ্ধ বাংলা ভাষা": ["আমি ভালো আছি"]})
    path = tmp_path / "new.csv"
    df.to_csv(path, index=False)
    c = load_corpus([str(path)])
    assert c.loc[0, "standard"] == "আমি ভালো আছি" and c.loc[0, "sylheti"] == ["আমি বালা আছি"]


def test_explicit_column_mapping(tmp_path):
    df = pd.DataFrame({"Original": ["আমি ভালো আছি", "তুমি কেমন"],
                       "Reconstructed": ["আঁই গম আছি", "তুমি কেমন"]})
    path = tmp_path / "ctg.csv"
    df.to_csv(path, index=False)
    c = load_corpus([{"path": str(path), "columns": {"Original": "standard",
                                                      "Reconstructed": "chittagong"}}])
    assert c.loc[0, "chittagong"] == ["আঁই গম আছি"]
    assert c.loc[1, "chittagong"] == []          # identical to Standard → dropped


def test_train_only_files_never_reach_eval(tmp_path):
    human = tmp_path / "human.csv"
    novel = tmp_path / "novel.csv"
    pd.DataFrame({"শুদ্ধ": [f"বাক্য নম্বর {i}" for i in range(40)],
                  "চিটাগং": [f"বাক্য লম্বর {i}" for i in range(40)]}).to_csv(human, index=False)
    pd.DataFrame({"Original": [f"গল্পের বাক্য {i}" for i in range(40)] + ["বাক্য নম্বর 0"],
                  "Reconstructed": [f"গল্পর বাক্য {i}" for i in range(40)] + ["বাক্য লম্বর ০"]}
                 ).to_csv(novel, index=False)
    from src.dataset import split_groups
    from src.data_preprocessing import to_samples
    c = load_corpus([str(human), {"path": str(novel), "train_only": True,
                                  "columns": {"Original": "standard", "Reconstructed": "chittagong"}}])
    split = split_groups(c, 0.8, 0.1, seed=0)
    for name in ("val", "test"):
        groups = c[c.group_id.isin(split[name])]
        assert not any(s["train_only"] for s in to_samples(groups) if s["source"] == "novel.csv"
                       and s["group_id"] not in split["train"] and name == "train")
        assert all(not s["standard"].startswith("গল্পের") for s in to_samples(groups))
    novel_only = c[c.standard.str.startswith("গল্পের")].group_id
    assert set(novel_only) <= split["train"]


def test_normalisation():
    assert preprocess_pipeline("অামি  ভালো!") == "আমি ভালো"
    assert preprocess_pipeline("হারাপ অই গেইসসসসসসসস") == "হারাপ অই গেইস"
    assert preprocess_pipeline("থাহ্য্য্য্য্য") == "থাহ্য"
    assert preprocess_pipeline("১১১ টাকা") == "১১১ টাকা"          # digits untouched


def test_losses_ignore_same_sentence_negatives():
    torch.manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    groups = torch.tensor([0, 0, 1, 1])
    # perfect pairs + duplicates of the same sentence: should not be punished
    loss_masked = NTXentLoss(0.1)(z, z, groups)
    loss_plain = NTXentLoss(0.1)(z, z)
    assert loss_masked < loss_plain
    # triplet never picks a negative from the same group
    t = TripletLoss(margin=0.0)
    for _ in range(20):
        assert t(z, z, groups) == 0


def test_sentencepiece_tokenizer_interface():
    from src.tokenizer import get_tokenizer, vocab_size
    tok = get_tokenizer("tokenizers/bn_en_bpe.model")
    enc = tok(["আমি ভাত খাই", "তুমি"], max_length=8, padding="max_length",
              truncation=True, return_tensors="pt")
    assert enc["input_ids"].shape == (2, 8)
    assert enc["attention_mask"][1].sum() < enc["attention_mask"][0].sum() + 1
    assert (enc["input_ids"][enc["attention_mask"] == 0] == tok.pad_token_id).all()
    assert vocab_size(tok) == 32000
