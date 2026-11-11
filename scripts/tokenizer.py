"""
tokenizer.py — Domain-Specific Flood SLM Tokenizer
====================================================
Wraps the closed vocabulary (data/vocab.json) into a full-featured tokenizer
with encode/decode, batch collation, attention masks, and sequence assembly
for the multimodal transformer input format.

Sequence Layout:
  <|begin_of_text|>
  <|image_start|> [256 image tokens] <|image_end|>
  <|hydro_start|> [64 hydro tokens]  <|hydro_end|>
  <|desc_start|>  [text tokens...]   <|end_of_text|>
  <|pad|> ... <|pad|>                (padding to block_size)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

try:
    import torch
except ImportError:
    torch = None

from scripts.config import (
    DATA_DIR, SPECIAL_TOKENS, default_model, BPE_VOCAB_SIZE
)

try:
    from tokenizers import Tokenizer as HFTokenizer, models, pre_tokenizers, decoders, trainers
except ImportError:  # word-level fallback still works without the library
    HFTokenizer = None

BPE_TOKENIZER_FILE = "tokenizer.json"


def train_bpe_tokenizer(texts: List[str], out_dir: Path,
                        vocab_size: int = BPE_VOCAB_SIZE) -> "HFTokenizer":
    """
    Train a byte-level BPE tokenizer FROM SCRATCH on our own corpus (no pretrained
    weights or vocabularies). Byte-level means any string — any language, symbol
    or typo — can be encoded, so <|unk|> is never produced.

    Writes out_dir/tokenizer.json (full tokenizer) and out_dir/vocab.json
    ({token2id, id2token}) for inspection and backward compatibility.
    """
    if HFTokenizer is None:
        raise ImportError("pip install tokenizers")
    specials = list(SPECIAL_TOKENS.values())          # fixed order -> stable ids 0..N
    tok = HFTokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    out_dir = Path(out_dir)
    tok.save(str(out_dir / BPE_TOKENIZER_FILE))
    token2id = dict(sorted(tok.get_vocab().items(), key=lambda kv: kv[1]))
    with open(out_dir / "vocab.json", "w", encoding="utf-8") as f:
        json.dump({"token2id": token2id,
                   "id2token": {i: t for t, i in token2id.items()}},
                  f, indent=2, ensure_ascii=False)
    return tok


class FloodTokenizer:
    """
    Domain-specific word-level tokenizer for the Flood SLM.

    Responsibilities:
    1. Load the closed vocabulary from vocab.json.
    2. Encode raw text strings into integer token ID sequences.
    3. Decode integer token ID sequences back into readable text.
    4. Assemble the full multimodal input sequence with special delimiters.
    5. Pad / truncate batches to a uniform block_size with attention masks.
    """

    @classmethod
    def load(cls, vocab_path: Optional[Path] = None) -> "FloodTokenizer":
        """Convenience factory method to load tokenizer from disk."""
        return cls(vocab_path=vocab_path)

    def __init__(self, vocab_path: Optional[Path] = None):
        """
        Load vocabulary from disk.

        Args:
            vocab_path: Path to vocab.json. Defaults to data/vocab.json.
        """
        if vocab_path is None:
            vocab_path = DATA_DIR / "vocab.json"
        vocab_path = Path(vocab_path)

        # Byte-level BPE (subword) mode when a trained tokenizer.json sits next to
        # vocab.json: any input text encodes without <|unk|>.
        self._bpe = None
        bpe_path = vocab_path.parent / BPE_TOKENIZER_FILE
        if bpe_path.exists() and HFTokenizer is not None:
            self._bpe = HFTokenizer.from_file(str(bpe_path))
            self.token2id = dict(self._bpe.get_vocab())
            self.id2token = {i: t for t, i in self.token2id.items()}
        else:
            with open(vocab_path, "r", encoding="utf-8") as f:
                vocab_data = json.load(f)
            self.token2id: Dict[str, int] = vocab_data["token2id"]
            # id2token keys in JSON are strings, convert to int
            self.id2token: Dict[int, str] = {
                int(k): v for k, v in vocab_data["id2token"].items()
            }

        self.vocab_size: int = len(self.token2id)
        self.block_size: int = default_model.block_size

        # Cache frequently used special token IDs
        self.pad_id: int = self.token2id[SPECIAL_TOKENS["pad_token"]]
        self.bos_id: int = self.token2id[SPECIAL_TOKENS["bos_token"]]
        self.eos_id: int = self.token2id[SPECIAL_TOKENS["eos_token"]]
        self.unk_id: int = self.token2id[SPECIAL_TOKENS["unknown"]]
        self.image_start_id: int = self.token2id[SPECIAL_TOKENS["image_start"]]
        self.image_end_id: int = self.token2id[SPECIAL_TOKENS["image_end"]]
        self.hydro_start_id: int = self.token2id[SPECIAL_TOKENS["hydro_start"]]
        self.hydro_end_id: int = self.token2id[SPECIAL_TOKENS["hydro_end"]]
        self.desc_start_id: int = self.token2id[SPECIAL_TOKENS["desc_start"]]
        self.missing_image_id: int = self.token2id[SPECIAL_TOKENS["missing_image"]]
        self.missing_hydro_id: int = self.token2id[SPECIAL_TOKENS["missing_hydro"]]
        # Note delimiters (absent in legacy word vocabularies)
        self.note_start_id: Optional[int] = self.token2id.get(SPECIAL_TOKENS["note_start"])
        self.note_end_id: Optional[int] = self.token2id.get(SPECIAL_TOKENS["note_end"])

        # Word-splitting regex: splits on whitespace, keeps words, symbols, and punctuation
        self._word_pattern = re.compile(r">=|<=|[\w']+|[.,!?;:()—–≥<>]")

    # ------------------------------------------------------------------
    # Core Encode / Decode
    # ------------------------------------------------------------------
    def encode(self, text: str) -> List[int]:
        """
        Convert a text string into a list of integer token IDs.

        Tokenization is word-level: splits on whitespace and punctuation.
        Unknown words map to <|unk|>.

        Args:
            text: Raw text string to tokenize.

        Returns:
            List of integer token IDs.
        """
        if self._bpe is not None:
            return self._bpe.encode(text, add_special_tokens=False).ids
        words = self._word_pattern.findall(text)
        # Exact-case hits (uppercase bin tokens like PEAK_Q_HIGH) are kept;
        # everything else is lowercased.
        words = [w if w in self.token2id else w.lower() for w in words]
        return [self.token2id.get(w, self.unk_id) for w in words]

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        """
        Convert a list of integer token IDs back into readable text.

        Args:
            ids: List of integer token IDs.
            skip_special: If True, omits special delimiter tokens from output.

        Returns:
            Decoded text string.
        """
        special_ids = {
            self.pad_id, self.bos_id, self.eos_id,
            self.image_start_id, self.image_end_id,
            self.hydro_start_id, self.hydro_end_id,
            self.desc_start_id, self.missing_image_id,
            self.missing_hydro_id,
        }
        if self._bpe is not None:
            special_ids |= {i for i in (self.note_start_id, self.note_end_id) if i is not None}
            kept = []
            for token_id in ids:
                if token_id == self.eos_id:
                    break
                if skip_special and token_id in special_ids:
                    continue
                kept.append(token_id)
            return self._bpe.decode(kept, skip_special_tokens=False)
        tokens = []
        for token_id in ids:
            if skip_special and token_id in special_ids:
                continue
            token_str = self.id2token.get(token_id, SPECIAL_TOKENS["unknown"])
            # Stop decoding at EOS
            if token_str == SPECIAL_TOKENS["eos_token"]:
                break
            tokens.append(token_str)
        return " ".join(tokens)

    # ------------------------------------------------------------------
    # Multimodal Sequence Assembly
    # ------------------------------------------------------------------
    def build_sequence(
        self,
        text_ids: List[int],
        n_image_tokens: int = 256,
        n_hydro_tokens: int = 64,
    ) -> Dict[str, torch.Tensor]:
        """
        Assemble the full multimodal input sequence with special delimiters,
        padding, and loss mask.

        The final token sequence layout is:
          [BOS] [IMG_START] [img_placeholder * 256] [IMG_END]
                [HYDRO_START] [hydro_placeholder * 64] [HYDRO_END]
                [DESC_START] [text_ids...] [EOS]
                [PAD] ... [PAD]

        During training, image and hydro placeholder positions will be replaced
        by continuous embeddings from the Image and Hydro projectors inside
        the model's forward pass. The placeholders here just reserve positions
        in the sequence for attention mask and positional embedding alignment.

        Args:
            text_ids: Pre-tokenized text description as integer IDs.
            n_image_tokens: Number of image spatial tokens (default 256).
            n_hydro_tokens: Number of hydrograph temporal tokens (default 64).

        Returns:
            Dict with keys:
              - "input_ids":     (block_size,) int64 — full token sequence
              - "attention_mask": (block_size,) int64 — 1 for real, 0 for padding
              - "loss_mask":     (block_size,) int64 — 1 only on text tokens (training target)
              - "text_start_pos": int — index where text tokens begin
              - "text_end_pos":   int — index where EOS sits
        """
        # Build the sequence piece by piece
        # Image section: [IMG_START] + 256 placeholders + [IMG_END]
        image_section = [self.image_start_id] + [self.pad_id] * n_image_tokens + [self.image_end_id]

        # Hydro section: [HYDRO_START] + 64 placeholders + [HYDRO_END]
        hydro_section = [self.hydro_start_id] + [self.pad_id] * n_hydro_tokens + [self.hydro_end_id]

        # Text section: [DESC_START] + text_ids + [EOS]
        text_section = [self.desc_start_id] + list(text_ids) + [self.eos_id]

        # Full sequence: [BOS] + image + hydro + text
        full_seq = [self.bos_id] + image_section + hydro_section + text_section

        # Truncate if exceeds block_size
        if len(full_seq) > self.block_size:
            # Truncate text tokens (preserve image + hydro + delimiters)
            overhead = len(full_seq) - self.block_size
            text_section = [self.desc_start_id] + list(text_ids)[:-overhead] + [self.eos_id]
            full_seq = [self.bos_id] + image_section + hydro_section + text_section

        seq_len = len(full_seq)

        # Pad to block_size
        n_pad = self.block_size - seq_len
        padded_seq = full_seq + [self.pad_id] * n_pad

        # Build attention mask: 1 for real tokens, 0 for padding
        attention_mask = [1] * seq_len + [0] * n_pad

        # Build loss mask: 1 only on the text tokens (after DESC_START, up to and including EOS)
        # The model should only compute cross-entropy loss on the text generation portion
        loss_mask = [0] * len(padded_seq)
        # Text starts after: BOS(1) + image_section + hydro_section + DESC_START(1)
        text_start_pos = 1 + len(image_section) + len(hydro_section) + 1  # first actual text token
        text_end_pos = seq_len - 1  # EOS position

        for i in range(text_start_pos, min(text_end_pos + 1, len(loss_mask))):
            loss_mask[i] = 1

        return {
            "input_ids": torch.tensor(padded_seq, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.long),
            "text_start_pos": text_start_pos,
            "text_end_pos": text_end_pos,
        }

    # ------------------------------------------------------------------
    # Batch Collation
    # ------------------------------------------------------------------
    def collate_batch(
        self,
        sequences: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """
        Collate a list of build_sequence outputs into a batched tensor dict.

        Args:
            sequences: List of dicts from build_sequence().

        Returns:
            Dict with batched tensors:
              - "input_ids":      (B, block_size)
              - "attention_mask": (B, block_size)
              - "loss_mask":      (B, block_size)
        """
        return {
            "input_ids": torch.stack([s["input_ids"] for s in sequences]),
            "attention_mask": torch.stack([s["attention_mask"] for s in sequences]),
            "loss_mask": torch.stack([s["loss_mask"] for s in sequences]),
        }

    # ------------------------------------------------------------------
    # Utility Methods
    # ------------------------------------------------------------------
    def get_special_token_id(self, name: str) -> int:
        """
        Get the integer ID for a named special token.

        Args:
            name: Key from SPECIAL_TOKENS dict (e.g., "pad_token", "bos_token").

        Returns:
            Integer token ID.
        """
        token_str = SPECIAL_TOKENS[name]
        return self.token2id[token_str]

    def get_special_token_ids(self) -> Dict[str, int]:
        """
        Get a mapping of all special token names to their integer token IDs.
        Includes both canonical short keys and SPECIAL_TOKENS keys.
        """
        return {
            "pad": self.pad_id,
            "bos": self.bos_id,
            "eos": self.eos_id,
            "unk": self.unk_id,
            "image_start": self.image_start_id,
            "image_end": self.image_end_id,
            "hydro_start": self.hydro_start_id,
            "hydro_end": self.hydro_end_id,
            "desc_start": self.desc_start_id,
            "missing_image": self.missing_image_id,
            "missing_hydro": self.missing_hydro_id,
            **({"note_start": self.note_start_id} if self.note_start_id is not None else {}),
            **({"note_end": self.note_end_id} if self.note_end_id is not None else {}),
            "pad_token": self.pad_id,
            "bos_token": self.bos_id,
            "eos_token": self.eos_id,
            "unknown": self.unk_id,
        }

    def __len__(self) -> int:
        """Return vocabulary size."""
        return self.vocab_size

    def __repr__(self) -> str:
        return (
            f"FloodTokenizer(vocab_size={self.vocab_size}, "
            f"block_size={self.block_size}, "
            f"pad_id={self.pad_id}, bos_id={self.bos_id}, eos_id={self.eos_id})"
        )
