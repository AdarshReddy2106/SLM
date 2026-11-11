"""
dataset.py — Multimodal Flood Dataset & DataLoader with Modality Dropout
========================================================================
Implements:
  • FloodMultimodalDataset: PyTorch Dataset for multimodal flood data with
    reproducible Modality Dropout (p_drop=0.20 default) during training.
  • pad_multimodal_collate: Collate function with target alignment & padding.
  • create_data_loaders: Factory for Train/Val/Test DataLoaders.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from scripts.config import (
    DATA_DIR, SPECIAL_TOKENS, default_model, default_training
)


def build_note_context(note_ids, note_start_id: int, note_end_id: int) -> torch.Tensor:
    """<|note_start|> note tokens <|note_end|> as a 1-D LongTensor."""
    note_ids = torch.as_tensor(note_ids, dtype=torch.long)
    return torch.cat([
        torch.tensor([note_start_id], dtype=torch.long),
        note_ids,
        torch.tensor([note_end_id], dtype=torch.long),
    ])


class FloodMultimodalDataset(Dataset):
    """
    Multimodal Dataset for Flood SLM.

    Supports:
      1. Train/Val/Test splitting by Year.
      2. Configurable Modality Dropout during training:
         - p_drop probability of dropping image (hydro only)
         - p_drop probability of dropping hydro (image only)
         - (1 - 2*p_drop) probability of keeping both
      3. Explicit modes for evaluation ("both", "image_only", "hydro_only").
      4. Modality frequency tracking and reproducible random seeds.
      5. Preservation of original ground-truth targets.
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        split: str = "train",
        modality_dropout_prob: float = 0.20,
        fixed_mode: Optional[str] = None,
        seed: Optional[int] = None,
        years: Optional[List[int]] = None,
        note_prob: float = 0.5,
        use_notes: bool = False,
        note_start_id: Optional[int] = None,
        note_end_id: Optional[int] = None,
    ):
        super().__init__()
        self.split = split
        # User-note context: training includes the plan's note with probability
        # note_prob (note dropout, so the model must still read map + hydrograph);
        # val/test include it only when use_notes=True.
        self.note_prob = float(note_prob)
        self.use_notes = bool(use_notes)
        self.note_start_id = note_start_id
        self.note_end_id = note_end_id
        self.modality_dropout_prob = float(modality_dropout_prob)
        self.fixed_mode = fixed_mode  # None, "both", "image_only", "hydro_only"
        self.seed = seed

        # Filter records by years if specified
        if years is not None:
            self.records = [r for r in records if r["year"] in years]
        else:
            self.records = records

        # Reproducible RNG for modality dropout
        self.rng = np.random.RandomState(seed if seed is not None else 42)

        # Modality occurrence counter
        self.modality_counts: Dict[str, int] = {
            "both": 0,
            "image_only": 0,
            "hydro_only": 0,
        }

    def reset_stats(self):
        """Reset modality count tracker."""
        self.modality_counts = {"both": 0, "image_only": 0, "hydro_only": 0}

    def get_modality_distribution(self) -> Dict[str, float]:
        """Return percentage distribution of sampled modalities."""
        total = sum(self.modality_counts.values())
        if total == 0:
            return {k: 0.0 for k in self.modality_counts}
        return {k: v / total for k, v in self.modality_counts.items()}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.records[idx]

        # --------------------------------------------------------------
        # Determine Modality Availability
        # --------------------------------------------------------------
        if self.fixed_mode is not None:
            # Explicit inference or evaluation mode
            if self.fixed_mode == "both":
                img_pres, hyd_pres = 1.0, 1.0
                mode = "both"
            elif self.fixed_mode == "image_only":
                img_pres, hyd_pres = 1.0, 0.0
                mode = "image_only"
            elif self.fixed_mode == "hydro_only":
                img_pres, hyd_pres = 0.0, 1.0
                mode = "hydro_only"
            else:
                raise ValueError(f"Unknown fixed_mode: {self.fixed_mode}")
        elif self.split == "train" and self.modality_dropout_prob > 0.0:
            # Modality Dropout during Training
            u = self.rng.random()
            if u < self.modality_dropout_prob:
                # Drop image -> Hydro Only (p_drop)
                img_pres, hyd_pres = 0.0, 1.0
                mode = "hydro_only"
            elif u < 2 * self.modality_dropout_prob:
                # Drop hydro -> Image Only (p_drop)
                img_pres, hyd_pres = 1.0, 0.0
                mode = "image_only"
            else:
                # Both present (1 - 2*p_drop)
                img_pres, hyd_pres = 1.0, 1.0
                mode = "both"
        else:
            # Default validation / test / inference: both modalities present
            img_pres, hyd_pres = 1.0, 1.0
            mode = "both"

        self.modality_counts[mode] += 1

        # Text target: training samples a random paraphrase each time the record
        # is drawn (same facts, different wording); val/test use the canonical one.
        text_ids = item["text_token_ids"]
        variants = item.get("text_variant_ids")
        if self.split == "train" and self.fixed_mode is None and variants:
            text_ids = variants[self.rng.randint(len(variants))]

        # Optional user-note context, prepended to the text stream (no loss on it)
        n_context = 0
        note_ids = item.get("note_ids")
        if (note_ids is not None and len(note_ids) > 0 and self.note_start_id is not None):
            if self.split == "train" and self.fixed_mode is None:
                include = self.rng.random() < self.note_prob
            else:
                include = self.use_notes
            if include:
                context = build_note_context(note_ids, self.note_start_id, self.note_end_id)
                text_ids = torch.cat([context, text_ids])
                n_context = len(context)

        return {
            "n_context": n_context,
            "image_tokens": item["image_tokens"],
            "image_densities": item["image_densities"],
            "hydro_series": item["hydro_series"],
            "hydro_summary": item["hydro_summary"],
            "image_present": torch.tensor(img_pres, dtype=torch.float32),
            "hydro_present": torch.tensor(hyd_pres, dtype=torch.float32),
            "text_token_ids": text_ids,
            "sample_id": item["sample_id"],
            "year": item["year"],
            "plan": item["plan"],
            "severity_label": item["severity_label"],
            "binned_description": item["binned_description"],
            "raw_description": item.get("raw_description", ""),
            "ground_truth_facts": item["ground_truth_facts"],
            "modality_mode": mode,
        }


def pad_multimodal_collate(
    batch: List[Dict[str, Any]],
    pad_token_id: int = 0,
    eos_token_id: int = 2,
) -> Dict[str, Any]:
    """
    Pads text token sequences and aligns autoregressive targets for cross-entropy.

    Target sequence construction:
      For input text tokens [w_0, w_1, ..., w_{L-1}],
      target is [w_0, w_1, ..., w_{L-1}, eos_token_id],
      padded with -100 (ignored by F.cross_entropy).
    """
    B = len(batch)
    text_lens = [len(x["text_token_ids"]) for x in batch]
    max_len = max(text_lens) if text_lens else 0

    text_token_ids = torch.full((B, max_len), pad_token_id, dtype=torch.long)
    text_targets = torch.full((B, max_len + 1), -100, dtype=torch.long)

    for i, item in enumerate(batch):
        t_ids = item["text_token_ids"]
        L = len(t_ids)
        if L > 0:
            text_token_ids[i, :L] = t_ids
            text_targets[i, :L] = t_ids
            text_targets[i, L] = eos_token_id
            # Note context is input only: no loss on predicting note tokens
            n_ctx = int(item.get("n_context", 0))
            if n_ctx > 0:
                text_targets[i, :n_ctx] = -100
        else:
            text_targets[i, 0] = eos_token_id

    return {
        "text_token_ids": text_token_ids,
        "text_targets": text_targets,
        "text_lengths": torch.tensor(text_lens, dtype=torch.long),
        "image_tokens": torch.stack([x["image_tokens"] for x in batch]),
        "image_densities": torch.stack([x["image_densities"] for x in batch]),
        "hydro_series": torch.stack([x["hydro_series"] for x in batch]),
        "hydro_summary": torch.stack([x["hydro_summary"] for x in batch]),
        "image_present": torch.stack([x["image_present"] for x in batch]),
        "hydro_present": torch.stack([x["hydro_present"] for x in batch]),
        "sample_id": [x["sample_id"] for x in batch],
        "year": [x["year"] for x in batch],
        "plan": [x["plan"] for x in batch],
        "severity_label": [x["severity_label"] for x in batch],
        "binned_description": [x["binned_description"] for x in batch],
        "raw_description": [x["raw_description"] for x in batch],
        "ground_truth_facts": [x["ground_truth_facts"] for x in batch],
        "modality_modes": [x["modality_mode"] for x in batch],
    }


def create_data_loaders(
    dataset_path: Optional[Path] = None,
    batch_size: int = 16,
    modality_dropout_prob: float = 0.20,
    seed: int = 42,
    train_years: Optional[List[int]] = None,
    val_years: Optional[List[int]] = None,
    test_years: Optional[List[int]] = None,
    num_workers: int = 0,
    pad_token_id: int = 0,
    eos_token_id: int = 2,
    note_start_id: Optional[int] = None,
    note_end_id: Optional[int] = None,
    note_prob: float = 0.5,
) -> Tuple[
    DataLoader, DataLoader, DataLoader,
    FloodMultimodalDataset, FloodMultimodalDataset, FloodMultimodalDataset
]:
    """
    Factory creating Train, Val, and Test DataLoaders.
    Default splits:
      Train: Years 1–8 (80 samples)
      Val:   Year 9    (10 samples)
      Test:  Year 10   (10 samples)
    """
    if dataset_path is None:
        dataset_path = DATA_DIR / "processed_dataset.pt"

    if not Path(dataset_path).exists():
        raise FileNotFoundError(f"Processed dataset not found: {dataset_path}")

    data = torch.load(dataset_path, weights_only=False)
    records = data["records"]

    if train_years is None:
        train_years = [1, 2, 3, 4, 5, 6, 7, 8]
    if val_years is None:
        val_years = [9]
    if test_years is None:
        test_years = [10]

    train_ds = FloodMultimodalDataset(
        records=records,
        split="train",
        modality_dropout_prob=modality_dropout_prob,
        seed=seed,
        years=train_years,
        note_prob=note_prob,
        note_start_id=note_start_id,
        note_end_id=note_end_id,
    )

    val_ds = FloodMultimodalDataset(
        records=records,
        split="val",
        modality_dropout_prob=0.0,
        fixed_mode=None,  # both present by default
        seed=seed + 1,
        years=val_years,
    )

    test_ds = FloodMultimodalDataset(
        records=records,
        split="test",
        modality_dropout_prob=0.0,
        fixed_mode=None,
        seed=seed + 2,
        years=test_years,
    )

    collate_fn = lambda b: pad_multimodal_collate(
        b, pad_token_id=pad_token_id, eos_token_id=eos_token_id
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, test_loader, train_ds, val_ds, test_ds
