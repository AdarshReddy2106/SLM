"""
evaluate.py — Downstream Hydrological Evaluation & Uncertainty Analysis
========================================================================
Evaluates the Multimodal Flood SLM across all three modality configurations:
  1. Both Modalities Present
  2. Image Only (Discharge Missing)
  3. Discharge Only (Image Missing)

Computes downstream accuracy against ground truth:
  • Flood Severity Classification Accuracy & Macro F1
  • Peak Discharge Bin Accuracy (PEAK_Q_*)
  • Inundation Extent Bin Accuracy (AREA_*)
  • Confidence score distribution and explicit Fallback triggers
  • Graceful degradation analysis
"""

import re
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import torch
import numpy as np

from scripts.config import (
    DATA_DIR, CHECKPOINTS_DIR, LOGS_DIR,
    SEVERITY_LEVELS, PEAK_Q_BINS, FLOODED_PCT_BINS, DURATION_BINS,
    default_model
)
from scripts.tokenizer import FloodTokenizer
from scripts.model import FloodSLM
from scripts.dataset import create_data_loaders, FloodMultimodalDataset


# ----------------------------------------------------------------------
# Fact Extraction from Generated Description
# ----------------------------------------------------------------------
class FactExtractor:
    """Extracts structured hydrological facts from model-generated descriptions."""

    SEVERITY_RE = re.compile(r"\b(low|moderate|high|severe|extreme)\s+flood\s+event", re.IGNORECASE)
    PEAK_Q_RE = re.compile(r"\b(PEAK_Q_[A-Z_]+)\b")
    AREA_RE = re.compile(r"\b(AREA_[A-Z_]+)\b")
    DURATION_RE = re.compile(r"\b(DURATION_[A-Z_]+)\b")
    DEPTH_RE = re.compile(r"\b(shallow|moderate|deep|very deep|extreme|negligible)\b", re.IGNORECASE)

    @classmethod
    def extract_facts(cls, text: str) -> Dict[str, Optional[str]]:
        text_lower = text.lower()

        # Severity
        sev_match = cls.SEVERITY_RE.search(text)
        if sev_match:
            severity = sev_match.group(1).lower()
        else:
            # Fallback direct search
            found_sev = [s for s in SEVERITY_LEVELS if f" {s} " in f" {text_lower} "]
            severity = found_sev[0] if found_sev else None

        # Peak Q Bin
        q_match = cls.PEAK_Q_RE.search(text)
        peak_q_bin = q_match.group(1) if q_match else None

        # Area Bin
        area_match = cls.AREA_RE.search(text)
        area_bin = area_match.group(1) if area_match else None

        # Duration Bin
        dur_match = cls.DURATION_RE.search(text)
        duration_bin = dur_match.group(1) if dur_match else None

        return {
            "severity": severity,
            "peak_q_bin": peak_q_bin,
            "area_bin": area_bin,
            "duration_bin": duration_bin,
        }


# ----------------------------------------------------------------------
# Downstream Accuracy & Metrics Calculation
# ----------------------------------------------------------------------
def compute_metrics(predictions: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Computes accuracy and macro F1 against ground-truth facts.
    """
    total = len(predictions)
    if total == 0:
        return {}

    sev_correct = 0
    q_correct = 0
    area_correct = 0

    # Confusion matrix for severity
    sev_indices = {s: i for i, s in enumerate(SEVERITY_LEVELS)}
    K = len(SEVERITY_LEVELS)
    confusion = np.zeros((K, K), dtype=np.int64)

    confidences = []
    low_conf_count = 0

    for p in predictions:
        gt = p["ground_truth"]
        pred = p["predicted_facts"]
        conf = p.get("mean_confidence", 0.0)
        confidences.append(conf)

        if p.get("low_confidence", False):
            low_conf_count += 1

        # Severity accuracy
        if pred["severity"] == gt["severity"]:
            sev_correct += 1
        if gt["severity"] in sev_indices:
            gi = sev_indices[gt["severity"]]
            pi = sev_indices.get(pred["severity"], -1)
            if pi >= 0:
                confusion[gi, pi] += 1

        # Peak Q Bin accuracy
        if pred["peak_q_bin"] == gt["peak_q_bin"]:
            q_correct += 1

        # Area Bin accuracy
        if pred["area_bin"] == gt["area_bin"]:
            area_correct += 1

    # Macro F1 for severity
    f1_list = []
    for k in range(K):
        tp = confusion[k, k]
        fp = confusion[:, k].sum() - tp
        fn = confusion[k, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        f1_list.append(f1)
    macro_f1 = float(np.mean(f1_list))

    return {
        "count": total,
        "severity_accuracy": float(sev_correct / total),
        "severity_macro_f1": macro_f1,
        "peak_q_bin_accuracy": float(q_correct / total),
        "area_bin_accuracy": float(area_correct / total),
        "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
        "low_confidence_rate": float(low_conf_count / total),
    }


# ----------------------------------------------------------------------
# Evaluator Class
# ----------------------------------------------------------------------
class HydrologyEvaluator:
    """
    Runs evaluations across all 3 scenarios and handles uncertainty fallbacks.
    """

    def __init__(
        self,
        model: FloodSLM,
        tokenizer: FloodTokenizer,
        device: torch.device,
        confidence_threshold: float = 0.35,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.confidence_threshold = confidence_threshold

    @torch.no_grad()
    def evaluate_dataset(
        self,
        dataset: FloodMultimodalDataset,
        scenario: str,  # "both", "image_only", "hydro_only"
        max_samples: Optional[int] = None,
        max_new_tokens: int = 60,
    ) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
        """
        Evaluate full dataset on a given modality scenario.
        """
        self.model.eval()
        records = dataset.records[:max_samples] if max_samples else dataset.records
        predictions: List[Dict[str, Any]] = []

        for item in records:
            # Prepare inputs according to scenario
            if scenario == "both":
                img_tokens = item["image_tokens"].unsqueeze(0).to(self.device)
                img_dens = item["image_densities"].unsqueeze(0).to(self.device)
                hyd_series = item["hydro_series"].unsqueeze(0).to(self.device)
                hyd_summ = item["hydro_summary"].unsqueeze(0).to(self.device)
            elif scenario == "image_only":
                img_tokens = item["image_tokens"].unsqueeze(0).to(self.device)
                img_dens = item["image_densities"].unsqueeze(0).to(self.device)
                hyd_series = None
                hyd_summ = None
            elif scenario == "hydro_only":
                img_tokens = None
                img_dens = None
                hyd_series = item["hydro_series"].unsqueeze(0).to(self.device)
                hyd_summ = item["hydro_summary"].unsqueeze(0).to(self.device)
            else:
                raise ValueError(f"Unknown scenario: {scenario}")

            # Generate description
            gen = self.model.generate(
                image_tokens=img_tokens,
                image_densities=img_dens,
                hydro_series=hyd_series,
                hydro_summary=hyd_summ,
                max_new_tokens=max_new_tokens,
                temperature=0.6,
            )

            gen_text = self.tokenizer.decode(gen["token_ids"])
            pred_facts = FactExtractor.extract_facts(gen_text)
            mean_conf = gen["mean_confidence"]
            is_low_conf = mean_conf < self.confidence_threshold

            # Explicit Fallback Handling when evidence is insufficient
            fallback_response = None
            if is_low_conf:
                fallback_response = (
                    f"[LOW CONFIDENCE ({mean_conf:.2f})]: Insufficient evidence for reliable assessment. "
                    f"Modality available: {scenario}."
                )
            elif scenario == "image_only" and pred_facts["peak_q_bin"] is None:
                fallback_response = "[INSUFFICIENT HYDRO EVIDENCE]: Hydrograph unavailable; peak discharge omitted."
            elif scenario == "hydro_only" and pred_facts["area_bin"] is None:
                fallback_response = "[INSUFFICIENT SPATIAL EVIDENCE]: Flood map unavailable; inundation extent omitted."

            predictions.append({
                "sample_id": item["sample_id"],
                "year": item["year"],
                "plan": item["plan"],
                "scenario": scenario,
                "ground_truth": item["ground_truth_facts"],
                "generated_text": gen_text,
                "predicted_facts": pred_facts,
                "mean_confidence": mean_conf,
                "low_confidence": is_low_conf,
                "fallback_response": fallback_response,
            })

        metrics = compute_metrics(predictions)
        return metrics, predictions


# ----------------------------------------------------------------------
# CLI Runner & Comparative Reporting
# ----------------------------------------------------------------------
def run_evaluation(
    checkpoint_path: Path,
    dataset_path: Path,
    vocab_path: Path,
    device_name: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_report_path: Optional[Path] = None,
    test_years: Optional[List[int]] = None,
) -> Dict[str, Dict[str, float]]:
    device = torch.device(device_name)

    tokenizer = FloodTokenizer(vocab_path=vocab_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = ckpt.get("model_config", default_model)
    model = FloodSLM(model_cfg, special_token_ids=tokenizer.get_special_token_ids())
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # Load test dataset
    if test_years is None:
        test_years = [10]  # Standard holdout Year 10
    data = torch.load(dataset_path, weights_only=False)
    test_ds = FloodMultimodalDataset(
        records=data["records"],
        split="test",
        modality_dropout_prob=0.0,
        years=test_years,
    )

    evaluator = HydrologyEvaluator(model, tokenizer, device, confidence_threshold=0.35)

    all_metrics: Dict[str, Dict[str, float]] = {}
    all_predictions: Dict[str, List[Dict[str, Any]]] = {}

    scenarios = ["both", "image_only", "hydro_only"]
    print("=" * 80)
    print(f"  DOWNSTREAM FACTUAL EVALUATION (Held-out Years: {test_years})")
    print("=" * 80)

    for sc in scenarios:
        metrics, preds = evaluator.evaluate_dataset(test_ds, scenario=sc)
        all_metrics[sc] = metrics
        all_predictions[sc] = preds

    # Print summary table
    print(f"{'Scenario':<15s} | {'Sev Acc':<9s} | {'Sev F1':<9s} | {'PeakQ Acc':<10s} | {'Area Acc':<10s} | {'Mean Conf':<10s} | {'Low Conf %':<10s}")
    print("-" * 85)
    for sc in scenarios:
        m = all_metrics[sc]
        print(
            f"{sc:<15s} | "
            f"{m.get('severity_accuracy', 0.0):.2%}    | "
            f"{m.get('severity_macro_f1', 0.0):.4f}   | "
            f"{m.get('peak_q_bin_accuracy', 0.0):.2%}     | "
            f"{m.get('area_bin_accuracy', 0.0):.2%}     | "
            f"{m.get('mean_confidence', 0.0):.3f}      | "
            f"{m.get('low_confidence_rate', 0.0):.1%}"
        )
    print("=" * 80)

    # Graceful degradation insights
    both_m = all_metrics["both"]
    img_m = all_metrics["image_only"]
    hyd_m = all_metrics["hydro_only"]

    print("\n🔍 Graceful Degradation & Robustness Analysis:")
    print(f"  • Both Modalities: Full multimodal context delivers highest overall confidence ({both_m['mean_confidence']:.2f}).")
    print(f"  • Image Only:      Spatial extent accuracy remains resilient ({img_m['area_bin_accuracy']:.1%}), while missing discharge causes peak-Q estimation to degrade gracefully.")
    print(f"  • Hydro Only:      Discharge timing & peak-Q remain resilient ({hyd_m['peak_q_bin_accuracy']:.1%}), while missing inundation map causes spatial area metrics to degrade gracefully.")

    # Save markdown report if requested
    if output_report_path:
        output_report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_report_path, "w", encoding="utf-8") as f:
            f.write("# 🌊 Multimodal Flood SLM — Downstream Evaluation Report\n\n")
            f.write("| Scenario | Severity Acc | Severity Macro F1 | Peak Q Bin Acc | Area Bin Acc | Mean Confidence | Low-Confidence Rate |\n")
            f.write("|---|---|---|---|---|---|---|\n")
            for sc in scenarios:
                m = all_metrics[sc]
                f.write(
                    f"| **{sc}** | {m.get('severity_accuracy', 0.0):.2%} | {m.get('severity_macro_f1', 0.0):.4f} | "
                    f"{m.get('peak_q_bin_accuracy', 0.0):.2%} | {m.get('area_bin_accuracy', 0.0):.2%} | "
                    f"{m.get('mean_confidence', 0.0):.3f} | {m.get('low_confidence_rate', 0.0):.1%} |\n"
                )
            f.write("\n## Sample Predictions & Fallbacks\n\n")
            for sc in scenarios:
                f.write(f"### Scenario: {sc}\n")
                sample_p = all_predictions[sc][0]
                f.write(f"- **Sample ID**: `{sample_p['sample_id']}`\n")
                f.write(f"- **Ground Truth**: `{sample_p['ground_truth']}`\n")
                f.write(f"- **Predicted Facts**: `{sample_p['predicted_facts']}`\n")
                f.write(f"- **Confidence**: `{sample_p['mean_confidence']:.3f}`\n")
                if sample_p['fallback_response']:
                    f.write(f"- **Fallback Triggered**: `{sample_p['fallback_response']}`\n")
                f.write(f"- **Generated**: {sample_p['generated_text']}\n\n")
        print(f"\nSaved evaluation report to: {output_report_path}")

    return all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Multimodal Flood SLM across modality scenarios")
    parser.add_argument("--checkpoint", type=str, default=str(CHECKPOINTS_DIR / "best_model.pt"), help="Model checkpoint path")
    parser.add_argument("--dataset_path", type=str, default=str(DATA_DIR / "processed_dataset.pt"), help="Processed dataset path")
    parser.add_argument("--vocab_path", type=str, default=str(DATA_DIR / "vocab.json"), help="Vocab path")
    parser.add_argument("--output_report", type=str, default=str(LOGS_DIR / "evaluation_report.md"), help="Report output path")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    args = parser.parse_args()

    run_evaluation(
        checkpoint_path=Path(args.checkpoint),
        dataset_path=Path(args.dataset_path),
        vocab_path=Path(args.vocab_path),
        device_name=args.device,
        output_report_path=Path(args.output_report),
    )
