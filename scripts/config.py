"""
config.py — Configuration & Hyperparameters for Multimodal Flood SLM
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None
    _HAS_TORCH = False

# ==============================================================================
# 1. DIRECTORIES & PATHS
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FLOOD_DATA_DIR = PROJECT_ROOT / "BTP_FLOOD_DATA"
IMAGES_DIR = FLOOD_DATA_DIR 
EXCEL_PATH = PROJECT_ROOT / "Inputs_graphs.xlsx"
MANIFEST_CSV = DATA_DIR / "manifest.csv"
MANIFEST_JSONL = DATA_DIR / "manifest.jsonl"
CHECKPOINTS_DIR = PROJECT_ROOT / "models" / "checkpoints"
LOGS_DIR = PROJECT_ROOT / "logs"

CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 2. HYDROLOGICAL DEPTHS CLASSIFICATION
# ==============================================================================
# Class 0: Unflooded / Negligible (<0.1m) — White background
# Class 1: Shallow (0.1–0.5m) — Green
# Class 2: Moderate (0.5–1.0m) — Cyan
# Class 3: Deep (1.0–2.0m) — Blue
# Class 4: Very Deep (2.0–3.0m) — Purple
# Class 5: Extreme (≥3.0m) — Red
DEPTH_CLASSES = {
    0: {"name": "unflooded", "depth_range": "< 0.1 m", "color": "White"},
    1: {"name": "shallow",    "depth_range": "0.1–0.5 m", "color": "Green"},
    2: {"name": "moderate",   "depth_range": "0.5–1.0 m", "color": "Cyan"},
    3: {"name": "deep",       "depth_range": "1.0–2.0 m", "color": "Blue"},
    4: {"name": "very_deep",  "depth_range": "2.0–3.0 m", "color": "Purple"},
    5: {"name": "extreme",    "depth_range": "≥ 3.0 m",  "color": "Red"},
}

SEVERITY_LEVELS = ["low", "moderate", "high", "severe", "extreme"]


# ==============================================================================
# 3.BINS
# ==============================================================================
# Avoids out-of-vocabulary digit explosion and hallucination
# Labels are human-readable natural language (used directly in generated text)
PEAK_Q_BINS = [
    (0, 500, "very low"),
    (500, 1000, "low"),
    (1000, 2000, "moderate"),
    (2000, 3500, "high"),
    (3500, float("inf"), "extreme"),
]

FLOODED_PCT_BINS = [
    (0.0, 4.0, "minimal"),
    (4.0, 7.0, "moderate"),
    (7.0, 9.5, "extensive"),
    (9.5, float("inf"), "severe"),
]

# Part 2: Wave Dynamics & Structural Hazard Bins (Streamlined Telemetry)
VOLUME_BINS = [
    (0.0, 40000.0, "low"),
    (40000.0, 100000.0, "moderate"),
    (100000.0, float("inf"), "high"),
]

RISING_LIMB_BINS = [
    (0.0, 12.0, "gradual"),
    (12.0, 30.0, "moderate"),
    (30.0, float("inf"), "rapid"),
]

LAG_TIME_BINS = [
    (0.0, 60.0, "short"),
    (60.0, 80.0, "moderate"),
    (80.0, float("inf"), "extended"),
]

RECESSION_BINS = [
    (0.0, 10.0, "slow drainage"),
    (10.0, 30.0, "moderate drainage"),
    (30.0, float("inf"), "rapid drainage"),
]

DEEP_HAZARD_BINS = [
    (0.0, 22.0, "moderate deep water hazard"),
    (22.0, 35.0, "significant deep water hazard"),
    (35.0, float("inf"), "critical deep water hazard"),
]

# Structural Depth Coverage Tiers (Part 3)
CLASS5_COVERAGE_BINS = [
    (0.0, 0.5, "negligible"),
    (0.5, 5.0, "localized"),
    (5.0, 15.0, "notable"),
    (15.0, float("inf"), "widespread"),
]

CLASS4_COVERAGE_BINS = [
    (0.0, 2.0, "minimal"),
    (2.0, 10.0, "moderate"),
    (10.0, 25.0, "substantial"),
    (25.0, float("inf"), "extensive"),
]

# Directional Sectors (from 16x16 patch grid center of mass)
ROW_DIRECTIONS = ["northern", "central", "southern"]
COL_DIRECTIONS = ["western", "midstream", "eastern"]
VALID_SPATIAL_DIRECTIONS = [
    f"{r} {c}" for r in ROW_DIRECTIONS for c in COL_DIRECTIONS
]


# ==============================================================================
# 4. HARDWARE & COMPUTE CONFIGURATION
# ==============================================================================
@dataclass
class HardwareConfig:
    device: str = "cuda" if (_HAS_TORCH and torch.cuda.is_available()) else "cpu"
    dtype: Any = (torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32) if _HAS_TORCH else "float32"
    use_flash_attention: bool = True
    torch_compile: bool = False  # Enable in Linux/WSL or standard PyTorch 2.x
    num_workers: int = 4
    pin_memory: bool = True
    seed: int = 42


# ==============================================================================
# 5. MODEL ARCHITECTURE CONFIGURATION
# ==============================================================================
@dataclass
class SLMModelConfig:
    """
    Architecture configuration for Multimodal Flood SLM.
    """
    # Core Transformer Decoder
    d_model: int = 768               # embedding size (represents each token using 768 numbers)
    n_layer: int = 12                # Number of decoder blocks.Processes information through 12 layers to understand context.
    n_head: int = 12                 # Number of attention heads.Allows the model to focus on different relationships between tokens.
    d_ff: int = 3072                 # Feedforward network size.Gives the model more capacity to process information inside each block.
    dropout: float = 0.1             # Helps reduce overfitting.
    vocab_size: int = 2048           # The model can represent 2,048 distinct tokens.
    block_size: int = 768            # Max context window.Limits how many tokens the model can consider together.

    # Multimodal Encoders:
    # --- Image (Map) Encoder ---
    # Downsamples cropped discrete flood map (6 classes) to a 16x16 token grid = 256 tokens
    image_token_grid: Tuple[int, int] = (16, 16)
    image_num_tokens: int = 256      # 16 * 16
    image_num_classes: int = 6       # 0 TO 5 depth classes

    # --- Hydrograph (1D Series) Encoder ---
    hydro_resample_steps: int = 128  # Resampled fixed length
    hydro_conv_channels: int = 128   # 1D Conv feature maps
    hydro_num_tokens: int = 64       # Strided 1D Conv output tokens (128 timesteps -> 64 tokens)
    hydro_summary_features: int = 8  # Peak Q, mean Q, base Q, volume, duration, TTP, rising, recession

    # --- Modality Dropout ---
    # Randomly  drops one modality during training to enable image-only or hydro-only inference 
    modality_dropout_prob: float = 0.20  # 20% image dropped, 20% hydro dropped, 60% both present


# ==============================================================================
# 6. TRAINING & OPTIMIZATION CONFIGURATION
# ==============================================================================
@dataclass
class TrainingConfig:
    batch_size: int = 16           
    gradient_accumulation_steps: int = 2  # Effective batch size = 32
    learning_rate: float = 3e-4      # Peak learning rate
    min_learning_rate: float = 3e-5  # Cosine schedule minimum lr
    weight_decay: float = 0.1        # AdamW weight decay
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0           # Gradient clipping

    # Iteration & Step Control (nanoGPT)
    max_iters: int = 2000            # Total training iterations (steps)
    eval_interval: int = 100         # Evaluate model every N iterations
    eval_iters: int = 40             # How many batches to average over during evaluation
    warmup_iters: int = 100          # Linear learning rate warmup steps
    lr_decay_iters: int = 2000       # Learning rate decay steps (should equal max_iters)

    # Epoch-based Control (optional alternative)
    max_epochs: int = 80             # Total training epochs (if iterating per epoch)
    warmup_epochs: int = 5           # Linear warmup in epochs
    eval_interval_epochs: int = 2    # Evaluate every N epochs
    save_interval_epochs: int = 10

    # Cross-Validation 
    n_splits: int = 5                # 5-fold cross validation grouped by Year (2 years held out per fold)
    eval_year_holdout: List[int] = field(default_factory=lambda: [10])  # Canonical benchmark split (Year 10)


# ==============================================================================
# 7. SPECIAL TOKENS
# ==============================================================================
SPECIAL_TOKENS = {
    "pad_token": "<|pad|>",
    "bos_token": "<|begin_of_text|>",
    "eos_token": "<|end_of_text|>",
    "image_start": "<|image_start|>",
    "image_end": "<|image_end|>",
    "hydro_start": "<|hydro_start|>",
    "hydro_end": "<|hydro_end|>",
    "desc_start": "<|desc_start|>",
    "missing_image": "<|missing_image|>",
    "missing_hydro": "<|missing_hydro|>",
    "unknown": "<|unk|>",
    "note_start": "<|note_start|>",   # optional user note (context only, no loss)
    "note_end": "<|note_end|>",
}

# User notes (free text per plan, model INPUT): user_notes/yearX/planY.txt
USER_NOTES_DIR = PROJECT_ROOT / "user_notes"
MAX_NOTE_TOKENS = 200          # notes longer than this are truncated
BPE_VOCAB_SIZE = 4096          # target size of the from-scratch byte-level BPE vocabulary


# Default instantiated configs for convenience
default_hardware = HardwareConfig()
default_model = SLMModelConfig()
default_training = TrainingConfig()
