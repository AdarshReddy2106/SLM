"""
tokenizer.py — Domain-Specific Tokenizer for Multimodal Flood SLM
===================================================================
Provides FloodTokenizer: a closed-vocabulary tokenizer for flood description
text, with support for special modality tokens and sequence construction.

Compatible with the vocabulary produced by prepare_dataset.py.
"""

import re
import json
from pathlib import Path
from typing import Dict, List, Optional

from scripts.config import (
    DATA_DIR, SPECIAL_TOKENS,
    PEAK_Q_BINS, FLOODED_PCT_BINS, DURATION_BINS, SEVERITY_LEVELS,
)


class FloodTokenizer:
    """
    Closed-vocabulary domain tokenizer for the Flood SLM.

    Handles:
    - Text tokenization (word-level, domain-specific)
    - Special token management (BOS, EOS, modality markers, missing indicators)
    - Vocabulary persistence (save / load JSON)
    """

    def __init__(self, vocab_path: Optional[Path] = None):
        self.token2id: Dict[str, int] = {}
        self.id2token: Dict[int, str] = {}

        if vocab_path and Path(vocab_path).exists():
            self._load_vocab(vocab_path)
        else:
            self._build_base_vocab()

    # ------------------------------------------------------------------
    # Vocabulary construction
    # ------------------------------------------------------------------
    def _build_base_vocab(self):
        """Build vocabulary from special tokens and quantization bins."""
        for _name, tok in SPECIAL_TOKENS.items():
            self._add_token(tok)
        for _, _, b in PEAK_Q_BINS:
            self._add_token(b)
        for _, _, b in FLOODED_PCT_BINS:
            self._add_token(b)
        for _, _, b in DURATION_BINS:
            self._add_token(b)
        for s in SEVERITY_LEVELS:
            self._add_token(s)

    def _add_token(self, token: str):
        if token not in self.token2id:
            idx = len(self.token2id)
            self.token2id[token] = idx
            self.id2token[idx] = token

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _load_vocab(self, path: Path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.token2id = data["token2id"]
        self.id2token = {int(k): v for k, v in data["id2token"].items()}

    def save_vocab(self, path: Path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {"token2id": self.token2id, "id2token": self.id2token},
                f,
                indent=2,
            )

    # ------------------------------------------------------------------
    # Corpus fitting & encoding
    # ------------------------------------------------------------------
    _WORD_RE = re.compile(r"[\w']+|[.,!?;()\u2014\u2013\u2265<>]")

    def fit_text_corpus(self, texts: List[str]):
        """Tokenize texts into words / punctuation and add to vocabulary."""
        for text in texts:
            for w in self._WORD_RE.findall(text.lower()):
                self._add_token(w)

    def encode(self, text: str) -> List[int]:
        """Encode text string → list of token IDs."""
        unk_id = self.token2id[SPECIAL_TOKENS["unknown"]]
        return [
            self.token2id.get(w, unk_id)
            for w in self._WORD_RE.findall(text.lower())
        ]

    def decode(self, ids: List[int]) -> str:
        """Decode list of token IDs → text string."""
        return " ".join(
            self.id2token.get(i, SPECIAL_TOKENS["unknown"]) for i in ids
        )

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------
    def get_special_token_ids(self) -> Dict[str, int]:
        """Return a dict mapping SPECIAL_TOKENS *key names* → integer IDs."""
        return {name: self.token2id[tok] for name, tok in SPECIAL_TOKENS.items()}

    # fmt: off
    @property
    def pad_id(self) -> int:           return self.token2id[SPECIAL_TOKENS["pad_token"]]
    @property
    def bos_id(self) -> int:           return self.token2id[SPECIAL_TOKENS["bos_token"]]
    @property
    def eos_id(self) -> int:           return self.token2id[SPECIAL_TOKENS["eos_token"]]
    @property
    def image_start_id(self) -> int:   return self.token2id[SPECIAL_TOKENS["image_start"]]
    @property
    def image_end_id(self) -> int:     return self.token2id[SPECIAL_TOKENS["image_end"]]
    @property
    def hydro_start_id(self) -> int:   return self.token2id[SPECIAL_TOKENS["hydro_start"]]
    @property
    def hydro_end_id(self) -> int:     return self.token2id[SPECIAL_TOKENS["hydro_end"]]
    @property
    def desc_start_id(self) -> int:    return self.token2id[SPECIAL_TOKENS["desc_start"]]
    @property
    def missing_image_id(self) -> int: return self.token2id[SPECIAL_TOKENS["missing_image"]]
    @property
    def missing_hydro_id(self) -> int: return self.token2id[SPECIAL_TOKENS["missing_hydro"]]
    @property
    def vocab_size(self) -> int:       return len(self.token2id)
    # fmt: on

    def __len__(self):
        return len(self.token2id)
