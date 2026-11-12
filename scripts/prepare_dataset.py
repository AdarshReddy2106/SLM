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
from typing import Dict, List, Tuple, Any, Optional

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
    CLASS5_COVERAGE_BINS, CLASS4_COVERAGE_BINS, ROW_DIRECTIONS, COL_DIRECTIONS, VALID_SPATIAL_DIRECTIONS,
    SPECIAL_TOKENS, default_model, default_training,
    USER_NOTES_DIR, MAX_NOTE_TOKENS,
)
from scripts.tokenizer import FloodTokenizer, train_bpe_tokenizer
from scripts.text_variants import (
    build_slot_values, generate_description, generate_variants, template_vocabulary_text,
)

# Number of paraphrased target descriptions stored per sample (index 0 = canonical)
N_TEXT_VARIANTS = 64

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


def compute_spatial_direction(grid_tokens: np.ndarray, grid_densities: np.ndarray) -> Tuple[str, str, int, int]:
    """
    Computes severe hazard weighted center-of-mass and directional sector
    across the 16x16 grid (i=0..15 North to South, j=0..15 West to East).
    
    Returns:
        (row_dir, col_dir, class5_count, class4_count)
    """
    has_severe = np.any(grid_tokens >= 4)
    if has_severe:
        weights = grid_densities * (grid_tokens >= 4).astype(np.float32)
    else:
        weights = grid_densities * (grid_tokens > 0).astype(np.float32)

    total_w = float(np.sum(weights))
    if total_w < 1e-6:
        i_bar, j_bar = 7.5, 7.5  # Neutral basin center fallback
    else:
        gh, gw = grid_tokens.shape
        i_indices, j_indices = np.indices((gh, gw))
        i_bar = float(np.sum(i_indices * weights) / total_w)
        j_bar = float(np.sum(j_indices * weights) / total_w)

    # Row mapping (0..15 North to South)
    if i_bar < 5.5:
        row_dir = "northern"
    elif i_bar <= 9.5:
        row_dir = "central"
    else:
        row_dir = "southern"

    # Column mapping (0..15 West to East)
    if j_bar < 5.5:
        col_dir = "western"
    elif j_bar <= 9.5:
        col_dir = "midstream"
    else:
        col_dir = "eastern"

    c5_count = int(np.sum(grid_tokens == 5))
    c4_count = int(np.sum(grid_tokens == 4))
    return row_dir, col_dir, c5_count, c4_count


def format_binned_description(sample: Dict[str, Any]) -> str:
    """Canonical (reference) description — the first phrasing of every fact."""
    values, branch = build_slot_values(sample, get_bin)
    return generate_description(values, branch, canonical=True)


def format_description_variants(sample: Dict[str, Any], n: int, seed: int) -> List[str]:
    """[canonical] + (n-1) paraphrased descriptions carrying identical facts."""
    values, branch = build_slot_values(sample, get_bin)
    return generate_variants(values, branch, n=n, seed=seed)


def _legacy_format_binned_description(sample: Dict[str, Any]) -> str:
    """
    (Legacy, unused) original single fixed template, kept for reference.
    """
    severity = sample["severity_label"]
    q_bin = get_bin(sample["hydro_peak_discharge_cumec"], PEAK_Q_BINS)
    area_bin = get_bin(sample["img_flooded_pct"], FLOODED_PCT_BINS)
    dominant_depth = sample["img_dominant_class"]
    
    # Part 2: Wave Dynamics & Timing Bins (Streamlined)
    volume_tier = get_bin(sample["hydro_total_volume_cumec_hr"], VOLUME_BINS)
    flashiness = get_bin(sample["hydro_rising_limb_rate"], RISING_LIMB_BINS)
    lag_tier = get_bin(sample["hydro_time_to_peak_hours"], LAG_TIME_BINS)
    
    # Part 3: Depth Tiers & Directional Localization
    c5_pct = sample.get("img_class5_pct", 0.0)
    c4_pct = sample.get("img_class4_pct", 0.0)
    c5_tier = get_bin(c5_pct, CLASS5_COVERAGE_BINS)
    c4_tier = get_bin(c4_pct, CLASS4_COVERAGE_BINS)
    
    row_dir = sample.get("row_dir", "central")
    col_dir = sample.get("col_dir", "midstream")
    
    depth_name_map = {
        "class1": "shallow ( 0 . 1 – 0 . 5 m )",
        "class2": "moderate ( 0 . 5 – 1 . 0 m )",
        "class3": "deep ( 1 . 0 – 2 . 0 m )",
        "class4": "very deep ( 2 . 0 – 3 . 0 m )",
        "class5": "extreme ( >= 3 . 0 m )",
        "none": "negligible"
    }
    dominant_desc = depth_name_map.get(dominant_depth, dominant_depth)

    # Strictly factual depth and sector clauses
    if c5_pct >= 0.5:
        hazard_clause = (
            f"{c5_tier} class five extreme depths ( >= 3 . 0 m ) and "
            f"{c4_tier} class four very deep zones ( 2 . 0 – 3 . 0 m ) are concentrated in the "
            f"{row_dir} {col_dir} sector ."
        )
    elif c4_pct >= 2.0:
        hazard_clause = (
            f"{c4_tier} class four very deep zones ( 2 . 0 – 3 . 0 m ) are "
            f"concentrated in the {row_dir} {col_dir} sector ."
        )
    elif dominant_depth in ("class2", "class3"):
        hazard_clause = (
            f"moderate to deep inundation is concentrated in the {row_dir} {col_dir} sector ."
        )
    else:
        hazard_clause = (
            f"shallow inundation ( 0 . 1 – 0 . 5 m ) is concentrated in the {row_dir} {col_dir} sector ."
        )
    
    text = (
        f"this is a {severity} flood event . "
        f"the peak river discharge is {q_bin} . "
        f"total flood runoff volume is {volume_tier} . "
        f"the flood wave exhibits a {flashiness} rising limb with {lag_tier} lag time . "
        f"inundation extent across the basin is {area_bin} . "
        f"the dominant water depth across flooded zones is {dominant_desc} ."
    )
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
# 4. VOCABULARY BUILDER & PRUNING
# ==============================================================================
PRUNED_STOPWORDS = {
    "generates", "storage", "demand", "onset", "before", "crest", "critical",
    "structural", "hazard", ":", ",", "presenting", "risk", "levee", "overtopping",
    "single", "story", "building", "submersion", "submerging", "ground", "floors",
    "threatening", "masonry", "walls", "vehicle", "flotation", "wading", "risks",
    "roof", "sheet", "impacting", "agricultural", "acreage", "secondary", "rural",
    "roadways", "foundation", "damage", "post", "recession", "indicates", "drainage",
    "channel", "requires", "targeted", "emergency", "response", "demands", "active",
    "monitoring", "embankments", "gates", "low-lying", "arterial", "roads"
}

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
        for _, _, b in VOLUME_BINS:
            for w in b.split():
                self._add_token(w.lower())
        for _, _, b in RISING_LIMB_BINS:
            for w in b.split():
                self._add_token(w.lower())
        for _, _, b in LAG_TIME_BINS:
            for w in b.split():
                self._add_token(w.lower())
        for _, _, b in CLASS5_COVERAGE_BINS:
            for w in b.split():
                self._add_token(w.lower())
        for _, _, b in CLASS4_COVERAGE_BINS:
            for w in b.split():
                self._add_token(w.lower())
        for r in ROW_DIRECTIONS:
            self._add_token(r.lower())
        for c in COL_DIRECTIONS:
            self._add_token(c.lower())
            
    def _add_token(self, token: str):
        if token.lower() in PRUNED_STOPWORDS:
            return
        if token not in self.token2id:
            idx = len(self.token2id)
            self.token2id[token] = idx
            self.id2token[idx] = token
            
    def _split(self, text: str) -> List[str]:
        """
        Split into words/punctuation. Special tokens existing in the vocab are
        preserved as-is; all other text is lowercased.
        """
        words = re.findall(r">=|<=|[\w']+|[.,!?;:()—–≥<>]", text)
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
    manifest_updated = False
    
    for row in raw_samples:
        q_vals = json.loads(row["hydro_discharge_values"])

        # Spatial direction & patch counts
        img_file = PROJECT_ROOT / row["image_path"]
        if not img_file.exists():
            y_val, p_val = row["year"], row["plan"]
            alt_candidates = [
                PROJECT_ROOT / "BTP_FLOOD_DATA" / f"year{y_val}" / f"plan{p_val}" / f"plan{p_val}.jpeg",
                PROJECT_ROOT / "BTP_FLOOD_DATA" / f"year{y_val}" / f"plan{p_val}.jpeg",
                PROJECT_ROOT / "images" / f"year{y_val}" / f"plan{p_val}.jpeg",
            ]
            for cand in alt_candidates:
                if cand.exists():
                    img_file = cand
                    row["image_path"] = str(cand.relative_to(PROJECT_ROOT)).replace("\\", "/")
                    manifest_updated = True
                    break
        if row.get("severe_hazard_direction"):
            parts = row["severe_hazard_direction"].strip().split()
            row_dir = parts[0] if len(parts) > 0 else "central"
            col_dir = parts[1] if len(parts) > 1 else "midstream"
            c5_patch_count = int(row.get("class5_patch_count", 0))
            c4_patch_count = int(row.get("class4_patch_count", 0))
        elif img_file.exists():
            gtok, gden = process_flood_map(img_file, grid_size=default_model.image_token_grid)
            row_dir, col_dir, c5_patch_count, c4_patch_count = compute_spatial_direction(gtok, gden)
            row["severe_hazard_direction"] = f"{row_dir} {col_dir}"
            row["class5_patch_count"] = c5_patch_count
            row["class4_patch_count"] = c4_patch_count
            manifest_updated = True
        else:
            row_dir, col_dir = "central", "midstream"
            c5_patch_count, c4_patch_count = 0, 0
            row["severe_hazard_direction"] = f"{row_dir} {col_dir}"
            row["class5_patch_count"] = 0
            row["class4_patch_count"] = 0
            manifest_updated = True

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
            "row_dir": row_dir,
            "col_dir": col_dir,
            "class5_patch_count": c5_patch_count,
            "class4_patch_count": c4_patch_count,
            "raw_discharge": q_vals,
            "image_rel_path": row["image_path"],
            "raw_description": row["description"],
        }
        # 1b. Load user note for this specific plan
        note_p = USER_NOTES_DIR / f"year{sample['year']}" / f"plan{sample['plan']}.txt"
        user_note = note_p.read_text(encoding="utf-8").strip() if note_p.exists() else ""
        sample["user_note"] = user_note

        # Generate script-based description variants for the 7 checkable facts
        script_variants = format_description_variants(
            sample, n=N_TEXT_VARIANTS, seed=sample["year"] * 1000 + sample["plan"]
        )

        # Ground Truth Text: Script-generated 7 facts come FIRST, followed by delimiter and user note
        if user_note:
            combined_variants = [f"{v} <|note_start|> {user_note}" for v in script_variants]
        else:
            combined_variants = script_variants

        sample["binned_description"] = combined_variants[0]
        sample["description_variants"] = combined_variants
        all_binned_descriptions.extend(combined_variants)
        parsed_samples.append(sample)

    # Save enriched manifest columns if computed
    if manifest_updated:
        fieldnames = list(raw_samples[0].keys())
        if "severe_hazard_direction" not in fieldnames:
            fieldnames.extend(["severe_hazard_direction", "class5_patch_count", "class4_patch_count"])
        with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(raw_samples)
        print(f"Enriched and saved directional columns to {MANIFEST_CSV}")
        
    # 2. Build Closed Vocabulary
    notes_found = sum(bool(s.get("user_note")) for s in parsed_samples)
    print(f"User notes combined: {notes_found}/{len(parsed_samples)} (from {USER_NOTES_DIR})")

    # 2b. Train the from-scratch byte-level BPE tokenizer.
    # Corpus: 7-fact templates + combined descriptions (7 facts + user notes) + extra notes
    corpus = list(template_vocabulary_text()) + all_binned_descriptions
    corpus += [s["user_note"] for s in parsed_samples if s["year"] <= 8 and s["user_note"]]
    extra = USER_NOTES_DIR / "extra_corpus.txt"
    if extra.exists():
        corpus += [l for l in extra.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_bpe_tokenizer(corpus, DATA_DIR)
    vocab = FloodTokenizer(vocab_path=DATA_DIR / "vocab.json")
    print(f"BPE vocabulary size: {vocab.vocab_size} tokens "
          f"(trained on {len(corpus)} texts; saved data/tokenizer.json + data/vocab.json)")

    # Sanity check: no training text may contain <|unk|> (byte-level guarantees this)
    bad = [t for t in all_binned_descriptions if vocab.unk_id in vocab.encode(t)]
    if bad:
        raise RuntimeError(f"{len(bad)} descriptions contain unknown tokens, e.g.: {bad[0]}")
    n_unique = len(set(all_binned_descriptions))
    print(f"Distinct training descriptions: {n_unique} "
          f"({N_TEXT_VARIANTS} variants x {len(parsed_samples)} samples)")
    
    # 3. Compute Train-Split Normalization Statistics for Hydrographs
    # Standardize based on Years 1 to 8 (Prevents leakage from Val Year 9 and Test Year 10)
    train_q_samples = [s["raw_discharge"] for s in parsed_samples if s["year"] in [1, 2, 3, 4, 5, 6, 7, 8]]
    all_train_q = [val for seq in train_q_samples for val in seq]
    q_mean = float(np.mean(all_train_q))
    q_std = float(np.std(all_train_q))
    print(f"Hydrograph Training Norm (Years 1-8): Mean = {q_mean:.2f} cumec, Std = {q_std:.2f} cumec")
    
    # 4. Process Images & Resample Hydrographs
    processed_records = []
    print("\nProcessing multimodal tensors (cropping images + resampling hydrographs)...")
    
    for idx, sample in enumerate(parsed_samples):
        img_file = PROJECT_ROOT / sample["image_rel_path"]
        if not img_file.exists():
            y_val, p_val = sample["year"], sample["plan"]
            alt_candidates = [
                PROJECT_ROOT / "BTP_FLOOD_DATA" / f"year{y_val}" / f"plan{p_val}" / f"plan{p_val}.jpeg",
                PROJECT_ROOT / "BTP_FLOOD_DATA" / f"year{y_val}" / f"plan{p_val}.jpeg",
                PROJECT_ROOT / "images" / f"year{y_val}" / f"plan{p_val}.jpeg",
            ]
            for cand in alt_candidates:
                if cand.exists():
                    img_file = cand
                    break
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
        
        # Tokenize text descriptions (index 0 = canonical reference)
        variant_ids = [
            torch.tensor(vocab.encode(t), dtype=torch.long)
            for t in sample["description_variants"]
        ]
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
            "text_variant_ids": variant_ids,                                     # list of (SeqLen_k,)
            "note_text": sample["user_note"],
            "note_ids": torch.tensor(vocab.encode(sample["user_note"])[:MAX_NOTE_TOKENS],
                                     dtype=torch.long),                          # (NoteLen,) may be empty
            "description_variants": sample["description_variants"],
            "binned_description": sample["binned_description"],
            "raw_description": sample["raw_description"],
            "ground_truth_facts": {
                "peak_q": sample["hydro_peak_discharge_cumec"],
                "flooded_pct": sample["img_flooded_pct"],
                "dominant_class": sample["img_dominant_class"],
                "severity": sample["severity_label"],
                "peak_q_bin": get_bin(sample["hydro_peak_discharge_cumec"], PEAK_Q_BINS),
                "volume_tier": get_bin(sample["hydro_total_volume_cumec_hr"], VOLUME_BINS),
                "rising_limb_bin": get_bin(sample["hydro_rising_limb_rate"], RISING_LIMB_BINS),
                "lag_time_bin": get_bin(sample["hydro_time_to_peak_hours"], LAG_TIME_BINS),
                "area_bin": get_bin(sample["img_flooded_pct"], FLOODED_PCT_BINS),
                "dominant_depth": sample["img_dominant_class"],
            }
        })
        
        if (idx + 1) % 20 == 0 or (idx + 1) == len(parsed_samples):
            print(f"  Processed [{idx + 1}/{len(parsed_samples)}] samples")
            
    if len(processed_records) == 0:
        raise RuntimeError(
            f"ERROR: 0 records were processed! Please verify that images exist in {PROJECT_ROOT / 'BTP_FLOOD_DATA'}."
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
    per_year = {y: years.count(y) for y in sorted(set(years))}
    print(f"\nYear distribution (samples per year): {per_year}")
    print(f"Default Train Split: Years 1–8 ({sum(years.count(y) for y in range(1, 9))} samples)")
    print(f"Default Val Split:   Year 9  ({years.count(9)} samples)")
    print(f"Default Test Split:  Year 10 ({years.count(10)} samples)")


if __name__ == "__main__":
    prepare_flood_dataset()
