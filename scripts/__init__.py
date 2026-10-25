"""
scripts package — Multimodal Flood Small Language Model (SLM)
==============================================================
Provides tools, data preprocessing pipelines, model architectures,
and training routines for from-scratch multimodal flood risk assessment.
"""

__version__ = "0.1.0"

# Expose core configurations, dataclasses, and domain constants
try:
    from .config import (
        PROJECT_ROOT,
        DATA_DIR,
        IMAGES_DIR,
        EXCEL_PATH,
        MANIFEST_CSV,
        MANIFEST_JSONL,
        CHECKPOINTS_DIR,
        LOGS_DIR,
        DEPTH_CLASSES,
        SEVERITY_LEVELS,
        PEAK_Q_BINS,
        FLOODED_PCT_BINS,
        DURATION_BINS,
        SPECIAL_TOKENS,
        HardwareConfig,
        SLMModelConfig,
        TrainingConfig,
        default_hardware,
        default_model,
        default_training,
    )
    from .tokenizer import FloodTokenizer
    from .model import FloodSLM
    from .dataset import FloodMultimodalDataset, pad_multimodal_collate, create_data_loaders
    from .fact_evaluator import FactEvaluator, extract_all_facts
    from .evaluate import HydrologyEvaluator
except ImportError:
    pass

__all__ = [
    "__version__",
    "HardwareConfig",
    "SLMModelConfig",
    "TrainingConfig",
    "default_hardware",
    "default_model",
    "default_training",
    "DEPTH_CLASSES",
    "SEVERITY_LEVELS",
    "PEAK_Q_BINS",
    "FLOODED_PCT_BINS",
    "DURATION_BINS",
    "SPECIAL_TOKENS",
    "PROJECT_ROOT",
    "DATA_DIR",
    "IMAGES_DIR",
    "EXCEL_PATH",
    "MANIFEST_CSV",
    "MANIFEST_JSONL",
    "CHECKPOINTS_DIR",
    "LOGS_DIR",
    "FloodTokenizer",
    "FloodSLM",
    "FloodMultimodalDataset",
    "pad_multimodal_collate",
    "create_data_loaders",
    "FactEvaluator",
    "extract_all_facts",
    "HydrologyEvaluator",
]
