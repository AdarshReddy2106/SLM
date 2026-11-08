"""
prepare_dataset.py — Data Preprocessing, Quantization & Dataset Builder for Flood SLM
====================================================================================

"""

import os
import sys
import json
import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import torch
except ImportError:
    torch = None

# Ensure UTF-8 output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts.config import (
    PROJECT_ROOT, DATA_DIR, IMAGES_DIR, MANIFEST_CSV,
    DEPTH_CLASSES, SEVERITY_LEVELS, PEAK_Q_BINS, FLOODED_PCT_BINS,
    VOLUME_BINS, RISING_LIMB_BINS, LAG_TIME_BINS, RECESSION_BINS, DEEP_HAZARD_BINS,
    SPECIAL_TOKENS, default_model, default_training
)

# Reference RGB colors for Classes 1 to 5
REFERENCE_COLORS = {
    1: np.array([0, 128, 0], dtype=np.float32),     # Class 1: Green (0.1–0.5 m)
    2: np.array([0, 255, 255], dtype=np.float32),   # Class 2: Cyan (0.5–1.0 m)
    3: np.array([0, 0, 255], dtype=np.float32),     # Class 3: Blue (1.0–2.0 m)
    4: np.array([128, 0, 128], dtype=np.float32),   # Class 4: Purple (2.0–3.0 m)
    5: np.array([255, 0, 0], dtype=np.float32),     # Class 5: Red (≥ 3.0 m)
}

# Common active bounding box for flood maps (excluding white borders & legends)
CROP_Y_MIN, CROP_Y_MAX = 500, 1600   # Height = 1100
CROP_X_MIN, CROP_X_MAX = 380, 2700   # Width = 2320


# ==============================================================================
# 1. QUANTIZATION & BINNING HELPERS ==============================================================================
def get_bin(val: float, bins: List[Tuple[float, float, str]]) -> str:
    """Map a continuous scalar into a discrete domain token."""
    for low, high, label in bins:
        if low <= val < high:
            return label
    return bins[-1][2]


def format_binned_description(sample: Dict[str, Any]) -> str:
    """
    Generate a fact-dense, binned natural-language flood summary.
    Avoids arbitrary continuous floats to eliminate digit hallucination.
    Incorporates full wave dynamics and structural hazard diagnostics.
    """
    severity = sample["severity_label"]
    q_bin = get_bin(sample["hydro_peak_discharge_cumec"], PEAK_Q_BINS)
    area_bin = get_bin(sample["img_flooded_pct"], FLOODED_PCT_BINS)
    dominant_depth = sample["img_dominant_class"]
    
    # Part 2: Wave Dynamics, Timing & Structural Hazard Bins
    volume_tier = get_bin(sample["hydro_total_volume_cumec_hr"], VOLUME_BINS)
    flashiness = get_bin(sample["hydro_rising_limb_rate"], RISING_LIMB_BINS)
    lag_tier = get_bin(sample["hydro_time_to_peak_hours"], LAG_TIME_BINS)
    recession_tier = get_bin(sample["hydro_recession_rate"], RECESSION_BINS)
    
    deep_pct = sample.get("img_class4_pct", 0.0) + sample.get("img_class5_pct", 0.0)
    deep_hazard_tier = get_bin(deep_pct, DEEP_HAZARD_BINS)
    
    depth_name_map = {
        "class1": "shallow (0.1–0.5 m)",
        "class2": "moderate (0.5–1.0 m)",
        "class3": "deep (1.0–2.0 m)",
        "class4": "very deep (2.0–3.0 m)",
        "class5": "extreme (≥ 3.0 m)",
        "none": "negligible"
    }
    dominant_desc = depth_name_map.get(dominant_depth, dominant_depth)
    
    text = (
        f"This is a {severity} flood event. "
        f"The peak river discharge is {q_bin}. "
        f"Total flood runoff generates a {volume_tier} storage demand. "
        f"The flood wave exhibits a {flashiness} rising limb with {lag_tier} time before peak crest. "
        f"Inundation extent across the basin is {area_bin}. "
        f"The dominant water depth across flooded zones is {dominant_desc}. "
        f"Water depths exceeding two meters present a {deep_hazard_tier} to single-story structures. "
        f"Post-peak recession indicates {recession_tier} across the channel. "
    )
    
    if severity in ("severe", "extreme"):
        text += "High-velocity deep waters create catastrophic risks for riverine communities."
    elif severity == "high":
        text += "Widespread deep inundation requires targeted emergency flood response."
    elif severity == "moderate":
        text += "Moderate flood waters affect low-lying agricultural and riparian areas."
    else:
        text += "Flooding remains predominantly contained within natural river banks."
        
    return text


# ==============================================================================
# 2. IMAGE PREPROCESSING & TOKENIZATION 
# ==============================================================================
def process_flood_map(image_path: Path, grid_size: Tuple[int, int] = (16, 16)) -> Tuple[np.ndarray, np.ndarray]:
    """
    1. Crops map to active catchment bounding box.
    2. Maps RGB pixels directly to depth class IDs (0..5).
    3. Pools to grid_size using max-pooling (preserving narrow flood channels & deep waters).
    
    Returns:
        grid_tokens: (grid_size[0], grid_size[1]) of int64 class IDs (0..5)
        grid_densities: (grid_size[0], grid_size[1]) of float32 flooded fractions
    """
    img = np.array(Image.open(image_path).convert("RGB"), dtype=np.float32)
    cropped = img[CROP_Y_MIN:CROP_Y_MAX, CROP_X_MIN:CROP_X_MAX]
    H, W, _ = cropped.shape
    
    # White background (unflooded: Class 0)
    white_mask = cropped.mean(axis=2) > 240
    class_map = np.zeros((H, W), dtype=np.int64)
    
    # Classify non-white pixels into Classes 1 to 5 via nearest reference color
    non_white_pixels = cropped[~white_mask]
    if len(non_white_pixels) > 0:
        ref_keys = list(REFERENCE_COLORS.keys())
        ref_arr = np.stack([REFERENCE_COLORS[k] for k in ref_keys])  # (5, 3)
        dists = np.linalg.norm(non_white_pixels[:, None, :] - ref_arr[None, :, :], axis=2)
        class_map[~white_mask] = np.array(ref_keys)[np.argmin(dists, axis=1)]
        
    gh, gw = grid_size
    ch, cw = H // gh, W // gw
    grid_tokens = np.zeros((gh, gw), dtype=np.int64)
    grid_densities = np.zeros((gh, gw), dtype=np.float32)
    
    for i in range(gh):
        for j in range(gw):
            patch = class_map[i * ch : (i + 1) * ch, j * cw : (j + 1) * cw]
            grid_tokens[i, j] = int(patch.max())
            grid_densities[i, j] = float(np.mean(patch > 0))
            
    return grid_tokens, grid_densities


# ==============================================================================
# 3. HYDROGRAPH RESAMPLING & NORMALIZATION 
# ==============================================================================
def resample_hydrograph(discharge_values: List[float], target_steps: int = 128) -> np.ndarray:
    """
    Linearly resamples a hydrograph of arbitrary duration to target_steps points.
    Eliminates zero-padding and preserves peak flow timing.
    """
    raw_q = np.array(discharge_values, dtype=np.float32)
    n_raw = len(raw_q)
    x_old = np.linspace(0.0, 1.0, n_raw)
    x_new = np.linspace(0.0, 1.0, target_steps)
    return np.interp(x_new, x_old, raw_q).astype(np.float32)


# ==============================================================================
# 4. VOCABULARY BUILDER 
# ==============================================================================
class ClosedVocabulary:
    """
    Deterministic domain-specific vocabulary.
    Built from template words, quantization bin tokens, and special tokens.
    Guarantees no out-of-vocabulary words or split-dependent leakage.
    """
    def __init__(self):
        self.token2id: Dict[str, int] = {}
        self.id2token: Dict[int, str] = {}
        
        # Add special tokens
        for name, tok in SPECIAL_TOKENS.items():
            self._add_token(tok)
            
        # Add bin words and severity tokens to ensure stable token IDs
        for _, _, b in PEAK_Q_BINS:
            for w in b.split():
                self._add_token(w.lower())
        for _, _, b in FLOODED_PCT_BINS:
            for w in b.split():
                self._add_token(w.lower())
        for s in SEVERITY_LEVELS:
            self._add_token(s.lower())
            
    def _add_token(self, token: str):
        if token not in self.token2id:
            idx = len(self.token2id)
            self.token2id[token] = idx
            self.id2token[idx] = token
            
    def _split(self, text: str) -> List[str]:
        """
        Split into words/punctuation. Special tokens existing in the vocab are
        preserved as-is; all other text is lowercased.
        """
        words = re.findall(r"[\w']+|[.,!?;()—–≥<>]", text)
        return [w if w in self.token2id else w.lower() for w in words]

    def fit_text_corpus(self, texts: List[str]):
        """Tokenize text into words/punctuation and populate closed lexicon."""
        for text in texts:
            for w in self._split(text):
                self._add_token(w)
                
    def encode(self, text: str) -> List[int]:
        unk_id = self.token2id[SPECIAL_TOKENS["unknown"]]
        return [self.token2id.get(w, unk_id) for w in self._split(text)]
        
    def decode(self, ids: List[int]) -> str:
        tokens = [self.id2token.get(i, SPECIAL_TOKENS["unknown"]) for i in ids]
        return " ".join(tokens)
        
    def __len__(self):
        return len(self.token2id)


# ==============================================================================
# 5. DATASET PREPARATION PIPELINE
# ==============================================================================
def prepare_flood_dataset():
    print("=" * 75)
    print("Preparing Multimodal Flood SLM Dataset..")
    print("=" * 75)
    
    if not MANIFEST_CSV.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_CSV}")
        
    with open(MANIFEST_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        raw_samples = list(reader)
        
    print(f"Loaded {len(raw_samples)} samples from {MANIFEST_CSV}")
    
    # 1. Parse and build binned descriptions
    all_binned_descriptions = []
    parsed_samples = []
    
    for row in raw_samples:
        q_vals = json.loads(row["hydro_discharge_values"])
        sample = {
            "sample_id": row["sample_id"],
            "year": int(row["year"]),
            "plan": int(row["plan"]),
            "severity_label": row["severity_label"],
            "hydro_peak_discharge_cumec": float(row["hydro_peak_discharge_cumec"]),
            "hydro_mean_discharge_cumec": float(row["hydro_mean_discharge_cumec"]),
            "hydro_base_flow_cumec": float(row["hydro_base_flow_cumec"]),
            "hydro_total_volume_cumec_hr": float(row["hydro_total_volume_cumec_hr"]),
            "hydro_duration_hours": float(row["hydro_duration_hours"]),
            "hydro_time_to_peak_hours": float(row["hydro_time_to_peak_hours"]),
            "hydro_rising_limb_rate": float(row["hydro_rising_limb_rate_cumec_per_hr"]),
            "hydro_recession_rate": float(row["hydro_recession_rate_cumec_per_hr"]),
            "img_flooded_pct": float(row["img_flooded_pct"]),
            "img_dominant_class": row["img_dominant_class"],
            "img_class4_pct": float(row["img_class4_pct"]),
            "img_class5_pct": float(row["img_class5_pct"]),
            "raw_discharge": q_vals,
            "image_rel_path": row["image_path"],
            "raw_description": row["description"],
        }
        binned_desc = format_binned_description(sample)
        sample["binned_description"] = binned_desc
        all_binned_descriptions.append(binned_desc)
        parsed_samples.append(sample)
        
    # 2. Build Closed Vocabulary
    vocab = ClosedVocabulary()
    # Only the templated (binned) descriptions are fitted: they are the training
    # targets and contain no split-specific numbers. Fitting raw descriptions
    # would leak held-out-year numbers into the vocabulary.
    vocab.fit_text_corpus(all_binned_descriptions)
    print(f"Closed Vocabulary size: {len(vocab)} unique domain tokens")
    
    # Save vocabulary
    vocab_path = DATA_DIR / "vocab.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump({"token2id": vocab.token2id, "id2token": vocab.id2token}, f, indent=2)
    print(f"Saved vocabulary to: {vocab_path}")
    
    # 3. Compute Train-Split Normalization Statistics for Hydrographs
    # Standardize based on Years 1 to 8 (Issue 5 & 7)
    train_q_samples = [s["raw_discharge"] for s in parsed_samples if s["year"] <= 8]
    all_train_q = [val for seq in train_q_samples for val in seq]
    q_mean = float(np.mean(all_train_q))
    q_std = float(np.std(all_train_q))
    print(f"Hydrograph Training Norm: Mean = {q_mean:.2f} cumec, Std = {q_std:.2f} cumec")
    
    # 4. Process Images & Resample Hydrographs
    processed_records = []
    print("\nProcessing multimodal tensors (cropping images + resampling hydrographs)...")
    
    for idx, sample in enumerate(parsed_samples):
        img_file = PROJECT_ROOT / sample["image_rel_path"]
        if not img_file.exists():
            print(f"Warning: Image file missing: {img_file}")
            continue
            
        # Process flood map -> 16x16 discrete tokens + densities
        img_tokens, img_densities = process_flood_map(img_file, grid_size=default_model.image_token_grid)
        
        # Resample hydrograph -> 128 steps
        resampled_q = resample_hydrograph(sample["raw_discharge"], target_steps=default_model.hydro_resample_steps)
        normalized_q = (resampled_q - q_mean) / (q_std + 1e-6)
        
        # Summary scalar feature vector (8 continuous metrics)
        summary_vec = np.array([
            sample["hydro_peak_discharge_cumec"] / 4000.0,
            sample["hydro_mean_discharge_cumec"] / 2000.0,
            sample["hydro_base_flow_cumec"] / 500.0,
            sample["hydro_total_volume_cumec_hr"] / 200000.0,
            sample["hydro_duration_hours"] / 200.0,
            sample["hydro_time_to_peak_hours"] / 100.0,
            sample["hydro_rising_limb_rate"] / 200.0,
            sample["hydro_recession_rate"] / 50.0,
        ], dtype=np.float32)
        
        # Tokenize text description
        tokenized_desc = vocab.encode(sample["binned_description"])
        
        processed_records.append({
            "sample_id": sample["sample_id"],
            "year": sample["year"],
            "plan": sample["plan"],
            "severity_label": sample["severity_label"],
            # Multimodal tensors:
            "image_tokens": torch.tensor(img_tokens, dtype=torch.long),           # (16, 16)
            "image_densities": torch.tensor(img_densities, dtype=torch.float32),   # (16, 16)
            "hydro_series": torch.tensor(normalized_q, dtype=torch.float32),      # (128,)
            "hydro_summary": torch.tensor(summary_vec, dtype=torch.float32),       # (8,)
            "text_token_ids": torch.tensor(tokenized_desc, dtype=torch.long),      # (SeqLen,)
            "binned_description": sample["binned_description"],
            "raw_description": sample["raw_description"],
            "ground_truth_facts": {
                "peak_q": sample["hydro_peak_discharge_cumec"],
                "flooded_pct": sample["img_flooded_pct"],
                "dominant_class": sample["img_dominant_class"],
                "severity": sample["severity_label"],
                "peak_q_bin": get_bin(sample["hydro_peak_discharge_cumec"], PEAK_Q_BINS),
                "area_bin": get_bin(sample["img_flooded_pct"], FLOODED_PCT_BINS),
                "volume_tier": get_bin(sample["hydro_total_volume_cumec_hr"], VOLUME_BINS),
                "rising_limb_bin": get_bin(sample["hydro_rising_limb_rate"], RISING_LIMB_BINS),
                "lag_time_bin": get_bin(sample["hydro_time_to_peak_hours"], LAG_TIME_BINS),
                "recession_bin": get_bin(sample["hydro_recession_rate"], RECESSION_BINS),
                "deep_hazard_bin": get_bin(sample["img_class4_pct"] + sample["img_class5_pct"], DEEP_HAZARD_BINS),
            }
        })
        
        if (idx + 1) % 20 == 0 or (idx + 1) == len(parsed_samples):
            print(f"  Processed [{idx + 1}/{len(parsed_samples)}] samples")
            
    if len(processed_records) == 0:
        raise RuntimeError(
            f"ERROR: 0 records were processed! Please verify that images exist in {PROJECT_ROOT / 'images'}."
        )

    # 5. Save the Full Processed PyTorch Dataset
    out_file = DATA_DIR / "processed_dataset.pt"
    torch.save({
        "records": processed_records,
        "normalization": {"q_mean": q_mean, "q_std": q_std},
        "vocab_size": len(vocab),
        "special_tokens": SPECIAL_TOKENS,
    }, out_file)
    print(f"\nSuccessfully prepared and saved {len(processed_records)} records to:")
    print(f"--> {out_file}")
    
    # 6. Verify Holdout Splits (Group by Year)
    years = [r["year"] for r in processed_records]
    print(f"\nYear distribution: {sorted(list(set(years)))} (10 samples per year)")
    print(f"Default Train Split: Years 1–8 ({years.count(1)*8} samples)")
    print(f"Default Val Split:   Year 9  ({years.count(9)} samples)")
    print(f"Default Test Split:  Year 10 ({years.count(10)} samples)")


if __name__ == "__main__":
    prepare_flood_dataset()
