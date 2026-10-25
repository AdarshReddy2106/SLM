"""
config.py — Configuration & Hyperparameters for Multimodal Flood SLM
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Dict
import torch

# ==============================================================================
# 1. DIRECTORIES & PATHS
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = PROJECT_ROOT / "images"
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
PEAK_Q_BINS = [
    (0, 500, "PEAK_Q_VERY_LOW"),
    (500, 1000, "PEAK_Q_LOW"),
    (1000, 2000, "PEAK_Q_MODERATE"),
    (2000, 3500, "PEAK_Q_HIGH"),
    (3500, float("inf"), "PEAK_Q_EXTREME"),
]

FLOODED_PCT_BINS = [
    (0.0, 4.0, "AREA_MINIMAL"),
    (4.0, 7.0, "AREA_MODERATE"),
    (7.0, 9.5, "AREA_EXTENSIVE"),
    (9.5, float("inf"), "AREA_SEVERE"),
]

DURATION_BINS = [
    (0, 130, "DURATION_SHORT"),
    (130, 160, "DURATION_STANDARD"),
    (160, float("inf"), "DURATION_PROLONGED"),
]


# ==============================================================================
# 4. HARDWARE & COMPUTE CONFIGURATION
# ==============================================================================
@dataclass
class HardwareConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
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
    eval_year_holdout: List[int] = field(default_factory=lambda: [9, 10])  # Canonical benchmark split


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
}


# Default instantiated configs for convenience
default_hardware = HardwareConfig()
default_model = SLMModelConfig()
default_training = TrainingConfig()
