"""
train.py — Training Loop for Multimodal Flood SLM with Modality Dropout
=======================================================================
Pure PyTorch training loop supporting:
  • Configurable Modality Dropout (p_drop=0.20 default) during training
  • Detailed logging of modality distribution (Both vs Img-Only vs Hydro-Only)
  • Evaluation across all 3 scenarios: Both, Image-Only, Hydro-Only
  • Cosine learning rate schedule with warmup
  • Gradient accumulation & clipping
  • Checkpointing (latest & best models)
"""

import os
import sys
import math
import time
import json
import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from scripts.config import (
    PROJECT_ROOT, DATA_DIR, CHECKPOINTS_DIR, LOGS_DIR,
    HardwareConfig, SLMModelConfig, TrainingConfig, SPECIAL_TOKENS,
    default_model, default_training, default_hardware
)
from scripts.tokenizer import FloodTokenizer
from scripts.model import FloodSLM
from scripts.dataset import create_data_loaders, FloodMultimodalDataset, pad_multimodal_collate


# ----------------------------------------------------------------------
# Cosine Learning Rate Schedule with Warmup
# ----------------------------------------------------------------------
def get_lr(iter_num: int, args: argparse.Namespace) -> float:
    # 1. Linear warmup
    if iter_num < args.warmup_iters:
        return args.learning_rate * (iter_num + 1) / (args.warmup_iters + 1)
    # 2. Past lr_decay_iters: return min_learning_rate
    if iter_num > args.lr_decay_iters:
        return args.min_learning_rate
    # 3. Cosine decay
    decay_ratio = (iter_num - args.warmup_iters) / (args.lr_decay_iters - args.warmup_iters)
    assert 0.0 <= decay_ratio <= 1.0
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return args.min_learning_rate + coeff * (args.learning_rate - args.min_learning_rate)


# ----------------------------------------------------------------------
# Validation across All 3 Scenarios
# ----------------------------------------------------------------------
@torch.no_grad()
def evaluate_scenarios(
    model: FloodSLM,
    val_dataset: FloodMultimodalDataset,
    device: torch.device,
    pad_id: int,
    eos_id: int,
    note_start_id: Optional[int] = None,
    user_text_weight: float = 1.5,
    eval_batch_size: int = 16,
) -> Dict[str, float]:
    """
    Evaluates loss on the validation set across all 3 modality configurations:
      1. Both modalities present
      2. Image only (hydro dropped)
      3. Hydro only (image dropped)
    """
    model.eval()
    results: Dict[str, float] = {}

    for mode in ["both", "image_only", "hydro_only"]:
        val_dataset.fixed_mode = mode
        loader = DataLoader(
            val_dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            collate_fn=lambda b: pad_multimodal_collate(
                b,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                note_start_id=note_start_id,
                user_text_weight=user_text_weight,
            ),
        )

        total_loss = 0.0
        total_lm = 0.0
        total_conf = 0.0
        total_batches = 0

        for batch in loader:
            text_token_ids = batch["text_token_ids"].to(device)
            text_targets = batch["text_targets"].to(device)
            text_lengths = batch["text_lengths"].to(device)
            loss_weights = batch["loss_weights"].to(device)
            image_tokens = batch["image_tokens"].to(device)
            image_densities = batch["image_densities"].to(device)
            hydro_series = batch["hydro_series"].to(device)
            hydro_summary = batch["hydro_summary"].to(device)
            image_present = batch["image_present"].to(device)
            hydro_present = batch["hydro_present"].to(device)

            out = model(
                text_token_ids=text_token_ids,
                image_tokens=image_tokens,
                image_densities=image_densities,
                hydro_series=hydro_series,
                hydro_summary=hydro_summary,
                image_present=image_present,
                hydro_present=hydro_present,
                text_targets=text_targets,
                text_lengths=text_lengths,
                loss_weights=loss_weights,
            )
            loss = out["loss"]
            if not torch.isnan(loss):
                total_loss += loss.item()
                total_lm += out.get("lm_loss", loss).item()
                total_conf += out.get("conf_loss", torch.tensor(0.0)).item()
                total_batches += 1

        val_dataset.fixed_mode = None
        results[mode] = total_loss / max(total_batches, 1)
        results[f"{mode}_lm"] = total_lm / max(total_batches, 1)
        results[f"{mode}_conf"] = total_conf / max(total_batches, 1)

    return results


# ----------------------------------------------------------------------
# Main Training Routine
# ----------------------------------------------------------------------
def train(args: argparse.Namespace):
    # Set seeds for reproducibility
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    import numpy as np
    np.random.seed(args.seed)

    device = torch.device(args.device)
    print("=" * 75)
    print("  MULTIMODAL FLOOD SLM TRAINING")
    print("=" * 75)
    print(f"Device:                 {device}")
    print(f"Seed:                   {args.seed}")
    print(f"Modality Dropout Prob:  {args.modality_dropout_prob:.2f}")
    print(f"Confidence Loss Weight: {args.confidence_weight:.3f}")
    print(f"Max Iterations:         {args.max_iters}")
    print(f"Batch Size (Accum):     {args.batch_size} (effective {args.batch_size * args.gradient_accumulation_steps})")
    print(f"Peak Learning Rate:     {args.learning_rate}")
    print("=" * 75)

    # 1. Load Tokenizer & Vocabulary
    vocab_path = Path(args.vocab_path)
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocabulary not found at {vocab_path}. Run prepare_dataset.py first.")
    tokenizer = FloodTokenizer(vocab_path=vocab_path)
    print(f"Loaded tokenizer with {len(tokenizer)} domain tokens.")

    # 2. Setup DataLoaders
    train_loader, val_loader, test_loader, train_ds, val_ds, test_ds = create_data_loaders(
        dataset_path=Path(args.dataset_path),
        batch_size=args.batch_size,
        train_years=args.train_years,
        val_years=args.val_years,
        test_years=args.test_years,
        modality_dropout_prob=args.modality_dropout_prob,
        seed=args.seed,
        pad_token_id=tokenizer.pad_id,
        eos_token_id=tokenizer.eos_id,
        note_start_id=tokenizer.note_start_id,
        note_end_id=tokenizer.note_end_id,
        note_prob=args.note_prob,
        user_text_weight=args.user_text_weight,
    )
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}, Test samples: {len(test_ds)}")

    # 3. Instantiate Model
    model_cfg = SLMModelConfig(
        vocab_size=max(default_model.vocab_size, len(tokenizer) + 16),
        modality_dropout_prob=args.modality_dropout_prob,
    )
    model = FloodSLM(model_cfg, special_token_ids=tokenizer.get_special_token_ids())
    model.to(device)

    # 4. Setup Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
    )

    # 5. Tracking variables
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    train_iter = iter(train_loader)
    step_start_time = time.time()
    batch_modality_counts = {"both": 0, "image_only": 0, "hydro_only": 0}

    print("\nStarting training loop...")
    for iter_num in range(1, args.max_iters + 1):
        model.train()
        lr = get_lr(iter_num, args)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        accum_loss = 0.0
        accum_lm_loss = 0.0
        accum_conf_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for micro_step in range(args.gradient_accumulation_steps):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            # Track modality configurations in this micro-batch
            for mode in batch["modality_modes"]:
                batch_modality_counts[mode] = batch_modality_counts.get(mode, 0) + 1

            text_token_ids = batch["text_token_ids"].to(device)
            text_targets = batch["text_targets"].to(device)
            text_lengths = batch["text_lengths"].to(device)
            loss_weights = batch["loss_weights"].to(device)
            image_tokens = batch["image_tokens"].to(device)
            image_densities = batch["image_densities"].to(device)
            hydro_series = batch["hydro_series"].to(device)
            hydro_summary = batch["hydro_summary"].to(device)
            image_present = batch["image_present"].to(device)
            hydro_present = batch["hydro_present"].to(device)

            out = model(
                text_token_ids=text_token_ids,
                image_tokens=image_tokens,
                image_densities=image_densities,
                hydro_series=hydro_series,
                hydro_summary=hydro_summary,
                image_present=image_present,
                hydro_present=hydro_present,
                text_targets=text_targets,
                text_lengths=text_lengths,
                loss_weights=loss_weights,
            )

            # Combine losses with configurable confidence weight
            lm_loss = out["lm_loss"] if "lm_loss" in out else out["loss"]
            conf_loss = out.get("conf_loss", torch.tensor(0.0, device=device))
            loss = (lm_loss + args.confidence_weight * conf_loss) / args.gradient_accumulation_steps
            loss.backward()
            accum_loss += loss.item()
            accum_lm_loss = accum_lm_loss + lm_loss.item() / args.gradient_accumulation_steps
            accum_conf_loss = accum_conf_loss + conf_loss.item() / args.gradient_accumulation_steps

        # Gradient clipping
        if args.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        optimizer.step()

        # --------------------------------------------------------------
        # Logging & Diagnostics
        # --------------------------------------------------------------
        if iter_num % args.log_interval == 0 or iter_num == 1:
            elapsed = time.time() - step_start_time
            step_start_time = time.time()

            total_sampled = sum(batch_modality_counts.values())
            pct_both = (batch_modality_counts["both"] / max(total_sampled, 1)) * 100
            pct_img = (batch_modality_counts["image_only"] / max(total_sampled, 1)) * 100
            pct_hyd = (batch_modality_counts["hydro_only"] / max(total_sampled, 1)) * 100

            print(
                f"Iter {iter_num:4d}/{args.max_iters} | "
                f"Loss: {accum_loss:.4f} (LM: {accum_lm_loss:.4f}, Conf: {accum_conf_loss:.4f}) | "
                f"LR: {lr:.2e} | "
                f"Modalities: [Both: {pct_both:.1f}%, Img-Only: {pct_img:.1f}%, Hydro-Only: {pct_hyd:.1f}%] | "
                f"Speed: {args.log_interval / max(elapsed, 1e-4):.2f} it/s"
            )

        # --------------------------------------------------------------
        # Periodic Evaluation across All 3 Scenarios
        # --------------------------------------------------------------
        if iter_num % args.eval_interval == 0 or iter_num == args.max_iters:
            print("-" * 75)
            print(f"Evaluating validation set across scenarios at step {iter_num}...")
            val_losses = evaluate_scenarios(
                model=model,
                val_dataset=val_ds,
                device=device,
                pad_id=tokenizer.pad_id,
                eos_id=tokenizer.eos_id,
                note_start_id=tokenizer.note_start_id,
                user_text_weight=args.user_text_weight,
            )

            mean_val_loss = (val_losses["both"] + val_losses["image_only"] + val_losses["hydro_only"]) / 3.0
            print(
                f"  Val Loss (Both):       {val_losses['both']:.4f}\n"
                f"  Val Loss (Image Only): {val_losses['image_only']:.4f}\n"
                f"  Val Loss (Hydro Only): {val_losses['hydro_only']:.4f}\n"
                f"  Mean Across Scenarios: {mean_val_loss:.4f}"
            )

            # Sample text generation across the 3 scenarios
            sample_val = val_ds.records[0]
            print("\n  Sample Generation Verification (Val Sample 0):")
            for mode, img_arg, hyd_arg in [
                ("Both", sample_val["image_tokens"].unsqueeze(0).to(device), sample_val["hydro_series"].unsqueeze(0).to(device)),
                ("Image-Only", sample_val["image_tokens"].unsqueeze(0).to(device), None),
                ("Hydro-Only", None, sample_val["hydro_series"].unsqueeze(0).to(device)),
            ]:
                img_dens = sample_val["image_densities"].unsqueeze(0).to(device) if img_arg is not None else None
                hyd_summ = sample_val["hydro_summary"].unsqueeze(0).to(device) if hyd_arg is not None else None

                gen = model.generate(
                    image_tokens=img_arg,
                    image_densities=img_dens,
                    hydro_series=hyd_arg,
                    hydro_summary=hyd_summ,
                    max_new_tokens=140,
                    temperature=0.7,
                )
                gen_text = tokenizer.decode(gen["token_ids"])
                print(f"    [{mode:>10s}] Conf={gen['mean_confidence']:.2f} | Generated: {gen_text[:85]}...")

            print("-" * 75)

            # Checkpoint best model
            if mean_val_loss < best_val_loss:
                best_val_loss = mean_val_loss
                best_ckpt_path = checkpoint_dir / "best_model.pt"
                torch.save({
                    "iter_num": iter_num,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "val_losses": val_losses,
                    "model_config": model_cfg,
                    "special_token_ids": tokenizer.get_special_token_ids(),
                }, best_ckpt_path)
                print(f"  * Saved new BEST model checkpoint to {best_ckpt_path}")

            # Also save latest checkpoint
            latest_ckpt_path = checkpoint_dir / "latest_checkpoint.pt"
            torch.save({
                "iter_num": iter_num,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": mean_val_loss,
                "model_config": model_cfg,
                "special_token_ids": tokenizer.get_special_token_ids(),
            }, latest_ckpt_path)

    print("\n" + "=" * 75)
    print(f"Training Complete! Best Validation Loss across scenarios: {best_val_loss:.4f}")
    print(f"Best checkpoint: {checkpoint_dir / 'best_model.pt'}")
    print("=" * 75)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Multimodal Flood SLM with Modality Dropout")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size per micro-step")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument("--min_learning_rate", type=float, default=3e-5, help="Cosine minimum learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="AdamW weight decay")
    parser.add_argument("--beta1", type=float, default=0.9, help="AdamW beta1")
    parser.add_argument("--beta2", type=float, default=0.95, help="AdamW beta2")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient norm clip")
    parser.add_argument("--max_iters", type=int, default=300, help="Total training iterations")
    parser.add_argument("--warmup_iters", type=int, default=30, help="Warmup iterations")
    parser.add_argument("--lr_decay_iters", type=int, default=300, help="Cosine decay steps")
    parser.add_argument("--eval_interval", type=int, default=50, help="Evaluation interval")
    parser.add_argument("--log_interval", type=int, default=10, help="Console log interval")
    parser.add_argument("--modality_dropout_prob", type=float, default=0.20, help="Probability of dropping each modality")
    parser.add_argument("--note_prob", type=float, default=0.5, help="Probability a training sample includes its user note as context")
    parser.add_argument("--user_text_weight", type=float, default=1.5, help="Loss weight multiplier for user note tokens")
    parser.add_argument("--confidence_weight", type=float, default=0.1, help="Weight for confidence calibration loss")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use")
    parser.add_argument("--train_years", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8], help="Years for training")
    parser.add_argument("--val_years", type=int, nargs="+", default=[9], help="Years for validation")
    parser.add_argument("--test_years", type=int, nargs="+", default=[10], help="Years for testing")
    parser.add_argument("--dataset_path", type=str, default=str(DATA_DIR / "processed_dataset.pt"), help="Processed dataset path")
    parser.add_argument("--vocab_path", type=str, default=str(DATA_DIR / "vocab.json"), help="Vocab JSON path")
    parser.add_argument("--checkpoint_dir", type=str, default=str(CHECKPOINTS_DIR), help="Checkpoint directory")
    parser.add_argument("--log_dir", type=str, default=str(LOGS_DIR), help="Log directory")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
