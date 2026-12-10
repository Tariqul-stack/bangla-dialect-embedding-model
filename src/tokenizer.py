"""
Tokenizer loading.

``get_tokenizer(name)`` accepts either
  * a Hugging Face model id (e.g. "sagorsarker/bangla-bert-base"), or
  * a path to a SentencePiece ``.model`` file (e.g. "tokenizers/bn_en_bpe.model"),
and returns an object with the small Hugging Face-style interface the rest of
the code uses: ``tok(texts, max_length=, padding="max_length", truncation=True,
return_tensors="pt")``, ``len(tok)``, ``tok.get_vocab()``, ``tok.pad_token_id``,
``tok.name_or_path``, ``tok.tokenize(text)``.
"""

from __future__ import annotations

from pathlib import Path

import torch


class SentencePieceTokenizer:
    """Minimal Hugging Face-compatible wrapper around a SentencePiece model."""

    def __init__(self, model_file: str, add_bos_eos: bool = False):
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=str(model_file))
        self.name_or_path = str(model_file)
        self.add_bos_eos = add_bos_eos
        pad = self.sp.pad_id()
        self.pad_token_id = pad if pad >= 0 else 0
        self.unk_token_id = self.sp.unk_id()
        self.pad_token = self.sp.id_to_piece(self.pad_token_id)

    def __len__(self):
        return self.sp.get_piece_size()

    @property
    def vocab_size(self):
        return len(self)

    def get_vocab(self) -> dict:
        return {self.sp.id_to_piece(i): i for i in range(len(self))}

    def tokenize(self, text: str) -> list[str]:
        return self.sp.encode(text, out_type=str)

    def _encode(self, text: str, max_length: int | None, truncation: bool) -> list[int]:
        ids = self.sp.encode(text, out_type=int)
        if self.add_bos_eos:
            ids = [self.sp.bos_id()] + ids + [self.sp.eos_id()]
        if truncation and max_length:
            ids = ids[:max_length]
        return ids

    def __call__(self, texts, max_length: int | None = None, padding="max_length",
                 truncation: bool = True, return_tensors: str | None = None):
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        enc = [self._encode(t, max_length, truncation) for t in batch]
        if padding == "max_length" and max_length:
            width = max_length
        elif padding in (True, "longest"):
            width = max(len(e) for e in enc)
        else:
            width = None
        ids, mask = [], []
        for e in enc:
            n = len(e)
            if width is not None:
                e = e + [self.pad_token_id] * (width - n)
            ids.append(e)
            mask.append([1] * n + [0] * (len(e) - n))
        if return_tensors == "pt":
            return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}
        if single:
            return {"input_ids": ids[0], "attention_mask": mask[0]}
        return {"input_ids": ids, "attention_mask": mask}


def get_tokenizer(name: str = "sagorsarker/bangla-bert-base"):
    if str(name).endswith(".model") or Path(str(name)).suffix == ".model":
        if not Path(name).exists():
            raise FileNotFoundError(f"SentencePiece model not found: {name}")
        return SentencePieceTokenizer(name)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:                      # decoder-only models (e.g. Gemma)
        tok.pad_token = tok.eos_token
    return tok


def vocab_size(tok) -> int:
    """
    Embedding size needed for this tokenizer. Some vocab files (including
    sagorsarker/bangla-bert-base) contain ids larger than len(tokenizer).
    """
    return max(len(tok), max(tok.get_vocab().values()) + 1)


def unk_id(tok):
    return getattr(tok, "unk_token_id", None)
