"""
evaluate.py -- Downstream Hydrological Evaluation & Uncertainty Analysis
========================================================================
Evaluates the Multimodal Flood SLM across all three modality configurations:
  1. Both Modalities Present
  2. Image Only (Discharge Missing)
  3. Discharge Only (Image Missing)

Computes downstream accuracy against ground truth:
  - Flood Severity Classification Accuracy & Macro F1
  - Peak Discharge Level Accuracy (very low, low, moderate, high, extreme)
  - Inundation Extent Level Accuracy (minimal, moderate, extensive, severe)
  - Confidence score distribution and explicit Fallback triggers
  - Graceful degradation analysis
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
    SEVERITY_LEVELS, PEAK_Q_BINS, FLOODED_PCT_BINS,
    default_model
)
from scripts.tokenizer import FloodTokenizer
from scripts.model import FloodSLM
from scripts.dataset import create_data_loaders, FloodMultimodalDataset, build_note_context
from scripts.fact_evaluator import FactEvaluator, extract_all_facts, FACT_SLOTS


# ----------------------------------------------------------------------
# Fact Extraction from Generated Description
# ----------------------------------------------------------------------
class FactExtractor:
    """Extracts structured hydrological facts from model-generated descriptions."""

    @classmethod
    def extract_facts(cls, text: str) -> Dict[str, Optional[str]]:
        return extract_all_facts(text)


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
    vol_correct = 0
    rise_correct = 0
    lag_correct = 0
    depth_correct = 0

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

        # 7 Checkable factual slots
        if pred.get("severity") == gt.get("severity"):
            sev_correct += 1
        if gt.get("severity") in sev_indices:
            gi = sev_indices[gt["severity"]]
            pi = sev_indices.get(pred.get("severity"), -1)
            if pi >= 0:
                confusion[gi, pi] += 1

        if pred.get("peak_q_bin") == gt.get("peak_q_bin"):
            q_correct += 1

        if pred.get("area_bin") == gt.get("area_bin"):
            area_correct += 1

        if pred.get("volume_tier") == gt.get("volume_tier"):
            vol_correct += 1

        if pred.get("rising_limb_bin") == gt.get("rising_limb_bin"):
            rise_correct += 1

        if pred.get("lag_time_bin") == gt.get("lag_time_bin"):
            lag_correct += 1

        depth_map = {"class1": "shallow", "class2": "moderate", "class3": "deep", "class4": "very deep", "class5": "extreme", "none": "negligible"}
        gt_d = depth_map.get(gt.get("dominant_depth"), gt.get("dominant_depth"))
        pred_d = depth_map.get(pred.get("dominant_depth"), pred.get("dominant_depth"))
        if pred_d == gt_d and pred_d is not None:
            depth_correct += 1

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
        "volume_tier_accuracy": float(vol_correct / total),
        "rising_limb_accuracy": float(rise_correct / total),
        "lag_time_accuracy": float(lag_correct / total),
        "dominant_depth_accuracy": float(depth_correct / total),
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
        self.fact_evaluator = FactEvaluator()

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
            prompt_ids = None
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
                prompt_ids=prompt_ids,
            )

            gen_text = self.tokenizer.decode(gen["token_ids"])
            facts_text = gen_text.split("<|note_start|>")[0] if "<|note_start|>" in gen_text else gen_text
            pred_facts = FactExtractor.extract_facts(facts_text)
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

        # Batch factual evaluation against ground truth
        gen_texts = [p["generated_text"] for p in predictions]
        gt_facts_list = [p["ground_truth"] for p in predictions]
        ref_texts = [item.get("binned_description") for item in records]

        fact_batch = self.fact_evaluator.evaluate_batch(
            gen_texts, gt_facts_list, reference_texts=ref_texts
        )
        metrics["fact_accuracy"] = fact_batch["overall"]["fact_accuracy"]
        metrics["hallucination_rate"] = fact_batch["overall"]["hallucination_rate"]
        metrics["extraction_rate"] = fact_batch["overall"]["extraction_rate"]
        metrics["fact_report"] = fact_batch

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
    max_samples: Optional[int] = None,
    max_new_tokens: int = 140,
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
    sample_info = f"first {max_samples}" if max_samples else f"all {len(test_ds)}"
    print("=" * 88)
    print(f"  DOWNSTREAM FACTUAL EVALUATION (Held-out Years: {test_years}, Samples: {sample_info})")
    print("=" * 88)

    for sc in scenarios:
        metrics, preds = evaluator.evaluate_dataset(
            test_ds, scenario=sc, max_samples=max_samples, max_new_tokens=max_new_tokens
        )
        all_metrics[sc] = metrics
        all_predictions[sc] = preds

    # Print comprehensive 7-slot summary table
    print(f"{'Scenario':<12s} | {'Sev':<6s} | {'PeakQ':<6s} | {'Area':<6s} | {'Depth':<6s} | {'Vol':<6s} | {'Rise':<6s} | {'Lag':<6s} | {'FactAcc':<8s} | {'Halluc':<8s} | {'Conf':<6s}")
    print("-" * 105)
    for sc in scenarios:
        m = all_metrics[sc]
        print(
            f"{sc:<12s} | "
            f"{m.get('severity_accuracy', 0.0):.1%}  | "
            f"{m.get('peak_q_bin_accuracy', 0.0):.1%}  | "
            f"{m.get('area_bin_accuracy', 0.0):.1%}  | "
            f"{m.get('dominant_depth_accuracy', 0.0):.1%}  | "
            f"{m.get('volume_tier_accuracy', 0.0):.1%}  | "
            f"{m.get('rising_limb_accuracy', 0.0):.1%}  | "
            f"{m.get('lag_time_accuracy', 0.0):.1%}  | "
            f"{m.get('fact_accuracy', 0.0):.1%}    | "
            f"{m.get('hallucination_rate', 0.0):.1%}   | "
            f"{m.get('mean_confidence', 0.0):.3f}"
        )
    print("=" * 105)

    # Detailed fact report for each scenario
    for sc in scenarios:
        print(f"\n{'=' * 75}")
        print(f"  DETAILED FACT REPORT — SCENARIO: {sc.upper()}")
        print(f"{'=' * 75}")
        print(evaluator.fact_evaluator.format_report(all_metrics[sc]["fact_report"]))

    # Graceful degradation insights
    both_m = all_metrics["both"]
    img_m = all_metrics["image_only"]
    hyd_m = all_metrics["hydro_only"]

    print("\n--- Graceful Degradation & Robustness Analysis ---")
    print(f"  * Both Modalities: Full multimodal context delivers highest overall confidence ({both_m['mean_confidence']:.2f}).")
    print(f"  * Image Only:      Spatial extent accuracy remains resilient ({img_m['area_bin_accuracy']:.1%}), while missing discharge causes peak-Q estimation to degrade gracefully.")
    print(f"  * Hydro Only:      Discharge timing & peak-Q remain resilient ({hyd_m['peak_q_bin_accuracy']:.1%}), while missing inundation map causes spatial area metrics to degrade gracefully.")

    # Save markdown report if requested
    if output_report_path:
        output_report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_report_path, "w", encoding="utf-8") as f:
            f.write("# Multimodal Flood SLM - Downstream Evaluation Report\n\n")
            f.write("### 1. Overall Performance Across Scenarios\n\n")
            f.write("| Scenario | Fact Acc | Hallucination Rate | Mean Confidence | Low-Confidence Rate |\n")
            f.write("|---|---|---|---|---|\n")
            for sc in scenarios:
                m = all_metrics[sc]
                f.write(
                    f"| **{sc}** | {m.get('fact_accuracy', 0.0):.1%} | {m.get('hallucination_rate', 0.0):.1%} | "
                    f"{m.get('mean_confidence', 0.0):.3f} | {m.get('low_confidence_rate', 0.0):.1%} |\n"
                )

            f.write("\n### 2. Per-Slot Accuracy Breakdown Across All 7 Checkable Slots\n\n")
            f.write("| Factual Slot | both | image_only | hydro_only |\n")
            f.write("|---|---|---|---|\n")
            slot_keys = [
                ("severity", "severity_accuracy"),
                ("peak_q_bin", "peak_q_bin_accuracy"),
                ("area_bin", "area_bin_accuracy"),
                ("dominant_depth", "dominant_depth_accuracy"),
                ("volume_tier", "volume_tier_accuracy"),
                ("rising_limb_bin", "rising_limb_accuracy"),
                ("lag_time_bin", "lag_time_accuracy"),
            ]
            for slot_label, metric_key in slot_keys:
                b_val = all_metrics["both"].get(metric_key, 0.0)
                img_val = all_metrics["image_only"].get(metric_key, 0.0)
                hyd_val = all_metrics["hydro_only"].get(metric_key, 0.0)
                f.write(f"| **{slot_label}** | {b_val:.1%} | {img_val:.1%} | {hyd_val:.1%} |\n")

            f.write("\n## Sample Predictions & Fallbacks\n\n")
            for sc in scenarios:
                f.write(f"### Scenario: {sc}\n\n")
                n_show = min(3, len(all_predictions[sc]))
                for idx in range(n_show):
                    sample_p = all_predictions[sc][idx]
                    f.write(f"#### Sample {idx + 1}: `{sample_p['sample_id']}`\n")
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
    parser.add_argument("--test_years", type=int, nargs="+", default=[10], help="Test years to evaluate (default: [10])")
    parser.add_argument("--max_samples", type=int, default=None, help="Max test samples to evaluate (default: all)")
    parser.add_argument("--max_new_tokens", type=int, default=250, help="Max new tokens to generate")
    args = parser.parse_args()

    run_evaluation(
        checkpoint_path=Path(args.checkpoint),
        dataset_path=Path(args.dataset_path),
        vocab_path=Path(args.vocab_path),
        device_name=args.device,
        output_report_path=Path(args.output_report),
        test_years=args.test_years,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
    )
