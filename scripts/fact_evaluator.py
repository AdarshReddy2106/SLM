"""
fact_evaluator.py — Rule-Based Factual Evaluation for Flood SLM
================================================================
Extracts structured hydrological facts from generated text descriptions
and compares them against ground truth to measure factual accuracy,
hallucination rates, and per-category F1 scores.

The 4 facts extracted from every generated description:
  1. Severity       -> "moderate", "high", "severe", "extreme", "low"
  2. Peak Q Bin     -> "very low", "low", "moderate", "high", "extreme"
  3. Area Bin       -> "minimal", "moderate", "extensive", "severe"
  4. Dominant Depth -> "deep", "shallow", "moderate", "very deep", "extreme"

Usage:
  evaluator = FactEvaluator()
  result    = evaluator.evaluate_single(generated_text, ground_truth_facts)
  report    = evaluator.evaluate_batch(gen_texts, gt_facts_list)
"""

import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from scripts.config import (
    PEAK_Q_BINS, FLOODED_PCT_BINS,
    VOLUME_BINS, RISING_LIMB_BINS, LAG_TIME_BINS, RECESSION_BINS, DEEP_HAZARD_BINS,
    CLASS5_COVERAGE_BINS, CLASS4_COVERAGE_BINS, ROW_DIRECTIONS, COL_DIRECTIONS, VALID_SPATIAL_DIRECTIONS,
    SEVERITY_LEVELS, DEPTH_CLASSES,
)
from scripts.text_variants import extract_facts_from_templates


# ----------------------------------------------------------------------
# 1. FACT EXTRACTION — Regex parsers for each factual slot
# ----------------------------------------------------------------------

# All valid category tokens the model can emit
VALID_PEAK_Q_BINS = {b[2] for b in PEAK_Q_BINS}
VALID_AREA_BINS = {b[2] for b in FLOODED_PCT_BINS}
VALID_VOLUME_BINS = {b[2] for b in VOLUME_BINS}
VALID_RISING_LIMB_BINS = {b[2] for b in RISING_LIMB_BINS}
VALID_LAG_TIME_BINS = {b[2] for b in LAG_TIME_BINS}
VALID_RECESSION_BINS = {b[2] for b in RECESSION_BINS}
VALID_DEEP_HAZARD_BINS = {b[2] for b in DEEP_HAZARD_BINS}
VALID_CLASS5_TIERS = {b[2] for b in CLASS5_COVERAGE_BINS}
VALID_CLASS4_TIERS = {b[2] for b in CLASS4_COVERAGE_BINS}
VALID_SPATIAL_DIRECTIONS_SET = set(VALID_SPATIAL_DIRECTIONS)
VALID_SEVERITIES = set(SEVERITY_LEVELS)
VALID_DEPTH_NAMES = {v["name"] for v in DEPTH_CLASSES.values() if v["name"] != "unflooded"}
# "very_deep" appears as "very deep" in text
VALID_DEPTH_NAMES_TEXT = {"shallow", "moderate", "deep", "very deep", "extreme", "negligible"}

# Backward-compatibility maps for legacy uppercase tokens
LEGACY_PEAK_Q_MAP = {
    "PEAK_Q_VERY_LOW": "very low",
    "PEAK_Q_LOW": "low",
    "PEAK_Q_MODERATE": "moderate",
    "PEAK_Q_HIGH": "high",
    "PEAK_Q_EXTREME": "extreme",
}
LEGACY_AREA_MAP = {
    "AREA_MINIMAL": "minimal",
    "AREA_MODERATE": "moderate",
    "AREA_EXTENSIVE": "extensive",
    "AREA_SEVERE": "severe",
}


def extract_severity(text: str) -> Optional[str]:
    """Extract severity from 'This is a <severity> flood event.'"""
    m = re.search(r"this\s+is\s+(?:a|an)\s+(\w+)\s+flood\s+event", text, re.IGNORECASE)
    if m:
        sev = m.group(1).lower()
        if sev in VALID_SEVERITIES:
            return sev
    return None


def extract_peak_q_bin(text: str) -> Optional[str]:
    """Extract peak discharge level from 'discharge is <level>' or legacy PEAK_Q_* tokens."""
    # 1. Primary contextual pattern: anchored on discharge
    m = re.search(
        r"(?:peak\s+)?(?:river\s+)?discharge\s+(?:is\s+categorized\s+as|is\s+categorized|is)\s+(very\s+low|extreme|moderate|high|low)",
        text,
        re.IGNORECASE,
    )
    if m:
        token = m.group(1).lower().strip()
        if token in VALID_PEAK_Q_BINS:
            return token

    # 2. Secondary contextual fallback: search for valid discharge token near 'discharge'
    m2 = re.search(r"discharge[^\.\n;]*?\b(very\s+low|extreme|moderate|high|low)\b", text, re.IGNORECASE)
    if m2:
        token = m2.group(1).lower().strip()
        if token in VALID_PEAK_Q_BINS:
            return token

    # 3. Legacy uppercase tokens fallback for backward compatibility
    for legacy_tok, mapped_val in LEGACY_PEAK_Q_MAP.items():
        if legacy_tok in text:
            return mapped_val

    return None


def extract_area_bin(text: str) -> Optional[str]:
    """Extract inundation extent from 'basin is <extent>' or legacy AREA_* tokens."""
    # 1. Primary contextual pattern: anchored on basin / inundation extent
    m = re.search(
        r"(?:inundation\s+extent[^\.\n;]*?is|extent\s+across\s+the\s+basin\s+is|basin\s+is)\s+(minimal|moderate|extensive|severe)",
        text,
        re.IGNORECASE,
    )
    if m:
        token = m.group(1).lower().strip()
        if token in VALID_AREA_BINS:
            return token

    # 2. Secondary contextual fallback: search for valid area token near 'inundation' or 'basin'
    m2 = re.search(r"(?:inundation|basin)[^\.\n;]*?\b(minimal|moderate|extensive|severe)\b", text, re.IGNORECASE)
    if m2:
        token = m2.group(1).lower().strip()
        if token in VALID_AREA_BINS:
            return token

    # 3. Legacy uppercase tokens fallback for backward compatibility
    for legacy_tok, mapped_val in LEGACY_AREA_MAP.items():
        if legacy_tok in text:
            return mapped_val

    return None


def extract_dominant_depth(text: str) -> Optional[str]:
    """Extract dominant depth class from 'zones is <depth> (' or similar."""
    m = re.search(r"zones\s+is\s+((?:very\s+)?[\w]+)\s*\(", text, re.IGNORECASE)
    if m:
        depth = m.group(1).strip().lower()
        if depth in VALID_DEPTH_NAMES_TEXT:
            return depth
    # Broader fallback
    for name in ("very deep", "extreme", "deep", "moderate", "shallow", "negligible"):
        if re.search(rf"depth\s+(?:across\s+)?(?:flooded\s+)?zones\s+is\s+{name}", text, re.IGNORECASE):
            return name
    return None


def extract_volume_tier(text: str) -> Optional[str]:
    """Extract total volume tier from 'total flood runoff volume is <tier>'."""
    m = re.search(r"total\s+flood\s+runoff\s+volume\s+is\s+(low|moderate|high)", text, re.IGNORECASE)
    if m:
        token = m.group(1).lower().strip()
        if token in VALID_VOLUME_BINS:
            return token
    # Backward compatibility for legacy templates
    m2 = re.search(r"generates\s+a\s+(low|moderate|high)(?:\s+volume)?\s+storage\s+demand", text, re.IGNORECASE)
    if m2:
        return m2.group(1).lower().strip()
    m3 = re.search(r"\b(low|moderate|high)\s+volume\b", text, re.IGNORECASE)
    if m3:
        token = m3.group(1).lower().strip()
        if token in VALID_VOLUME_BINS:
            return token
    return None


def extract_rising_limb_bin(text: str) -> Optional[str]:
    """Extract rising limb flashiness from 'exhibits a <flashiness> rising limb'."""
    m = re.search(r"exhibits\s+a\s+(gradual|moderate|rapid)(?:[\s-]onset)?\s+rising\s+limb", text, re.IGNORECASE)
    if m:
        token = m.group(1).lower().strip()
        if token in VALID_RISING_LIMB_BINS:
            return token
    return None


def extract_lag_time_bin(text: str) -> Optional[str]:
    """Extract catchment lag time tier from 'with <tier> lag time'."""
    m = re.search(r"with\s+(short|moderate|extended)(?:\s+lag)?\s+lag\s+time", text, re.IGNORECASE)
    if m:
        token = m.group(1).lower().strip()
        if token in VALID_LAG_TIME_BINS:
            return token
    m2 = re.search(r"with\s+(short|moderate|extended)\s+(?:lag\s+)?time", text, re.IGNORECASE)
    if m2:
        token = m2.group(1).lower().strip()
        if token in VALID_LAG_TIME_BINS:
            return token
    return None


def extract_deep_hazard_bin(text: str) -> Optional[str]:
    """Extract deep hazard tier from 'present a <tier> to single-story structures' (legacy)."""
    m = re.search(r"present\s+a\s+(moderate\s+deep[\s-]water\s+hazard|significant\s+deep[\s-]water\s+hazard|critical\s+deep[\s-]water\s+hazard)", text, re.IGNORECASE)
    if m:
        return m.group(1).lower().strip().replace("-", " ")
    return None


def extract_recession_bin(text: str) -> Optional[str]:
    """Extract recession drainage tier (legacy)."""
    m = re.search(r"indicates\s+(slow\s+drainage|moderate\s+drainage|rapid\s+drainage)", text, re.IGNORECASE)
    if m:
        return m.group(1).lower().strip()
    return None


def extract_class5_tier(text: str) -> Optional[str]:
    """Extract Class 5 extreme depth coverage tier."""
    m = re.search(r"\b(negligible|localized|notable|widespread)\b\s+class\s+five", text, re.IGNORECASE)
    if m:
        token = m.group(1).lower().strip()
        if token in VALID_CLASS5_TIERS:
            return token
    # Implicit negligible in lower structural hazard / shallower descriptions
    if re.search(r"class\s+four\s+very\s+deep|moderate\s+to\s+deep\s+inundation|shallow\s+inundation|significant\s+structural|moderate\s+structural", text, re.IGNORECASE):
        return "negligible"
    return None


def extract_class4_tier(text: str) -> Optional[str]:
    """Extract Class 4 very deep coverage tier."""
    m = re.search(r"\b(minimal|moderate|substantial|extensive)\b\s+class\s+four", text, re.IGNORECASE)
    if m:
        token = m.group(1).lower().strip()
        if token in VALID_CLASS4_TIERS:
            return token
    # Implicit minimal in lower structural hazard / shallower descriptions
    if re.search(r"moderate\s+to\s+deep\s+inundation|shallow\s+inundation|moderate\s+structural|shallow\s+sheet", text, re.IGNORECASE):
        return "minimal"
    return None


def extract_spatial_direction(text: str) -> Optional[str]:
    """Extract spatial directional sector (e.g. 'northern eastern', 'central midstream')."""
    m = re.search(
        r"(?:concentrated\s+in|in|across)\s+the\s+(northern|central|southern)\s+(western|midstream|eastern)\s+sector",
        text,
        re.IGNORECASE,
    )
    if m:
        return f"{m.group(1).lower().strip()} {m.group(2).lower().strip()}"
    m2 = re.search(r"\b(northern|central|southern)\s+(western|midstream|eastern)\b", text, re.IGNORECASE)
    if m2:
        return f"{m2.group(1).lower().strip()} {m2.group(2).lower().strip()}"
    return None


# Map text depth names to internal class names used in ground_truth_facts
_DEPTH_TEXT_TO_CLASS = {
    "shallow": "class1", "moderate": "class2", "deep": "class3",
    "very deep": "class4", "extreme": "class5", "negligible": "none",
}
_DEPTH_CLASS_TO_TEXT = {v: k for k, v in _DEPTH_TEXT_TO_CLASS.items()}


# ----------------------------------------------------------------------
# 2. SINGLE-SAMPLE EVALUATION
# ----------------------------------------------------------------------

FACT_SLOTS = (
    "severity", "peak_q_bin", "area_bin", "dominant_depth",
    "volume_tier", "rising_limb_bin", "lag_time_bin",
    "class5_tier", "class4_tier", "spatial_direction",
)


def extract_all_facts(text: str) -> Dict[str, Optional[str]]:
    """
    Parse a generated description and return a dict of extracted facts.

    Returns:
        Dict with keys from FACT_SLOTS. Values are the extracted token
        strings, or None if extraction failed (= hallucination / malformed).
    """
    # 1. Paraphrase-grammar parser (handles every phrasing the model is trained on)
    facts = extract_facts_from_templates(text)
    # 2. Legacy regex fallbacks for anything the grammar parser did not find
    legacy = {
        "severity": extract_severity,
        "peak_q_bin": extract_peak_q_bin,
        "area_bin": extract_area_bin,
        "dominant_depth": extract_dominant_depth,
        "volume_tier": extract_volume_tier,
        "rising_limb_bin": extract_rising_limb_bin,
        "lag_time_bin": extract_lag_time_bin,
        "class5_tier": extract_class5_tier,
        "class4_tier": extract_class4_tier,
        "spatial_direction": extract_spatial_direction,
    }
    return {
        slot: (facts.get(slot) if facts.get(slot) is not None else fn(text))
        for slot, fn in legacy.items()
    }


def compare_facts(
    predicted: Dict[str, Optional[str]],
    ground_truth: Dict[str, object],
) -> Dict[str, Dict[str, object]]:
    """
    Compare extracted predicted facts against ground truth facts.

    Args:
        predicted:    Output of extract_all_facts() on the generated text.
        ground_truth: The 'ground_truth_facts' dict from processed_dataset.pt.

    Returns:
        Dict[slot_name -> {pred, gt, correct, extracted}]
    """
    results = {}

    # Severity
    gt_sev = ground_truth.get("severity")
    pred_sev = predicted.get("severity")
    results["severity"] = {
        "pred": pred_sev, "gt": gt_sev,
        "correct": pred_sev == gt_sev if pred_sev is not None else False,
        "extracted": pred_sev is not None,
    }

    # Peak Q Bin
    gt_pq = ground_truth.get("peak_q_bin")
    pred_pq = predicted.get("peak_q_bin")
    results["peak_q_bin"] = {
        "pred": pred_pq, "gt": gt_pq,
        "correct": pred_pq == gt_pq if pred_pq is not None else False,
        "extracted": pred_pq is not None,
    }

    # Area Bin
    gt_area = ground_truth.get("area_bin")
    pred_area = predicted.get("area_bin")
    results["area_bin"] = {
        "pred": pred_area, "gt": gt_area,
        "correct": pred_area == gt_area if pred_area is not None else False,
        "extracted": pred_area is not None,
    }

    # Dominant Depth
    gt_dom_class = ground_truth.get("dominant_class")
    gt_dom_text = _DEPTH_CLASS_TO_TEXT.get(gt_dom_class)
    pred_dom = predicted.get("dominant_depth")
    results["dominant_depth"] = {
        "pred": pred_dom, "gt": gt_dom_text,
        "correct": pred_dom == gt_dom_text if pred_dom is not None and gt_dom_text is not None else False,
        "extracted": pred_dom is not None,
    }

    # Additional Physical & Structural Slots (Parts 2 & 3)
    for slot in (
        "volume_tier", "rising_limb_bin", "lag_time_bin",
        "class5_tier", "class4_tier", "spatial_direction",
    ):
        gt_val = ground_truth.get(slot)
        pred_val = predicted.get(slot)
        results[slot] = {
            "pred": pred_val, "gt": gt_val,
            "correct": pred_val == gt_val if pred_val is not None and gt_val is not None else False,
            "extracted": pred_val is not None,
        }

    return results


# ----------------------------------------------------------------------
# 3. BATCH EVALUATION & METRICS
# ----------------------------------------------------------------------

class FactEvaluator:
    """
    Evaluates a batch of generated flood descriptions against ground truth.

    Computes:
      - Per-fact extraction rate (did the model produce a parseable fact?)
      - Per-fact accuracy (of those extracted, how many matched ground truth?)
      - Overall Fact Accuracy (fraction of all fact slots that are correct)
      - Hallucination Rate (fraction of extracted facts that are wrong)
      - Per-category Precision, Recall, F1 for severity and peak_q_bin
    """

    def evaluate_single(
        self,
        generated_text: str,
        ground_truth_facts: Dict[str, object],
        reference_text: Optional[str] = None,
    ) -> Dict[str, Dict[str, object]]:
        """
        Evaluate one generated description.

        Args:
            generated_text:     Decoded model output string.
            ground_truth_facts: The ground_truth_facts dict from the dataset record.
            reference_text:     Optional reference description (kept for backward compatibility).

        Returns:
            Per-slot comparison dict from compare_facts().
        """
        predicted = extract_all_facts(generated_text)
        return compare_facts(predicted, ground_truth_facts)

    def evaluate_batch(
        self,
        generated_texts: List[str],
        ground_truth_facts_list: List[Dict[str, object]],
        reference_texts: Optional[List[str]] = None,
    ) -> Dict[str, object]:
        """
        Evaluate a batch of generated descriptions and compute aggregate metrics.

        Args:
            generated_texts:        List of decoded generated strings.
            ground_truth_facts_list: Corresponding ground truth fact dicts.
            reference_texts:         Optional list of reference descriptions.

        Returns:
            Dict containing:
              - "per_sample": list of per-sample comparison results
              - "per_fact":   per-slot {extraction_rate, accuracy, n_correct, n_extracted, n_total}
              - "overall":    {fact_accuracy, hallucination_rate, extraction_rate}
              - "classification": per-category P/R/F1 for severity and peak_q_bin
        """
        n = len(generated_texts)
        assert n == len(ground_truth_facts_list), "Mismatched lengths"
        if reference_texts is not None:
            assert n == len(reference_texts), "Mismatched reference_texts length"

        per_sample = []
        for i in range(n):
            ref = reference_texts[i] if reference_texts is not None else None
            result = self.evaluate_single(generated_texts[i], ground_truth_facts_list[i], ref)
            per_sample.append(result)

        # ?? Per-fact aggregation ??
        per_fact = {}
        for slot in FACT_SLOTS:
            extracted = sum(1 for s in per_sample if s[slot]["extracted"])
            # Only count correctness where ground truth is available
            has_gt = [s for s in per_sample if s[slot]["gt"] is not None]
            correct = sum(1 for s in has_gt if s[slot]["correct"])
            n_with_gt = len(has_gt)

            per_fact[slot] = {
                "n_total": n,
                "n_with_gt": n_with_gt,
                "n_extracted": extracted,
                "n_correct": correct,
                "extraction_rate": extracted / n if n > 0 else 0.0,
                "accuracy": correct / n_with_gt if n_with_gt > 0 else 0.0,
            }

        # ?? Overall aggregation ??
        total_slots = 0
        total_correct = 0
        total_extracted = 0
        total_wrong = 0
        for slot in FACT_SLOTS:
            pf = per_fact[slot]
            total_slots += pf["n_with_gt"]
            total_correct += pf["n_correct"]
            total_extracted += min(pf["n_extracted"], pf["n_with_gt"])
            total_wrong += min(pf["n_extracted"], pf["n_with_gt"]) - pf["n_correct"]

        overall = {
            "fact_accuracy": total_correct / total_slots if total_slots > 0 else 0.0,
            "hallucination_rate": total_wrong / total_extracted if total_extracted > 0 else 0.0,
            "extraction_rate": total_extracted / total_slots if total_slots > 0 else 0.0,
        }

        # ?? Per-category classification metrics (P/R/F1) ??
        classification = {}
        for slot, categories in [
            ("severity", VALID_SEVERITIES),
            ("peak_q_bin", VALID_PEAK_Q_BINS),
            ("area_bin", VALID_AREA_BINS),
            ("volume_tier", VALID_VOLUME_BINS),
            ("rising_limb_bin", VALID_RISING_LIMB_BINS),
            ("lag_time_bin", VALID_LAG_TIME_BINS),
            ("class5_tier", VALID_CLASS5_TIERS),
            ("class4_tier", VALID_CLASS4_TIERS),
            ("spatial_direction", VALID_SPATIAL_DIRECTIONS_SET),
        ]:
            classification[slot] = self._compute_classification_metrics(
                per_sample, slot, categories
            )

        return {
            "per_sample": per_sample,
            "per_fact": per_fact,
            "overall": overall,
            "classification": classification,
        }

    @staticmethod
    def _compute_classification_metrics(
        per_sample: List[Dict],
        slot: str,
        categories: set,
    ) -> Dict[str, Dict[str, float]]:
        """Compute per-category Precision, Recall, F1 for a multi-class slot."""
        # Collect (pred, gt) pairs where both exist
        pairs = []
        for s in per_sample:
            pred = s[slot]["pred"]
            gt = s[slot]["gt"]
            if pred is not None and gt is not None:
                pairs.append((pred, gt))

        metrics = {}
        for cat in sorted(categories):
            tp = sum(1 for p, g in pairs if p == cat and g == cat)
            fp = sum(1 for p, g in pairs if p == cat and g != cat)
            fn = sum(1 for p, g in pairs if p != cat and g == cat)

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

            metrics[cat] = {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "support": tp + fn,  # number of ground truth instances
            }

        # Macro averages
        cats_with_support = [m for m in metrics.values() if m["support"] > 0]
        if cats_with_support:
            macro_p = sum(m["precision"] for m in cats_with_support) / len(cats_with_support)
            macro_r = sum(m["recall"] for m in cats_with_support) / len(cats_with_support)
            macro_f1 = sum(m["f1"] for m in cats_with_support) / len(cats_with_support)
        else:
            macro_p = macro_r = macro_f1 = 0.0

        metrics["macro_avg"] = {
            "precision": round(macro_p, 4),
            "recall": round(macro_r, 4),
            "f1": round(macro_f1, 4),
            "support": sum(m["support"] for m in metrics.values() if "support" in m and m != metrics.get("macro_avg")),
        }

        return metrics

    def format_report(self, report: Dict[str, object]) -> str:
        """
        Format the output of evaluate_batch() into a human-readable string.
        """
        lines = []
        lines.append("=" * 72)
        lines.append("  FLOOD SLM - FACT-BASED EVALUATION REPORT")
        lines.append("=" * 72)

        # Overall
        ov = report["overall"]
        lines.append(f"\n  Overall Fact Accuracy:    {ov['fact_accuracy']:.1%}")
        lines.append(f"  Hallucination Rate:      {ov['hallucination_rate']:.1%}")
        lines.append(f"  Extraction Rate:         {ov['extraction_rate']:.1%}")

        # Per-fact table
        lines.append(f"\n  {'Fact Slot':<20} {'Extracted':>10} {'Correct':>10} {'Accuracy':>10}")
        lines.append("  " + "-" * 52)
        for slot in FACT_SLOTS:
            pf = report["per_fact"][slot]
            acc_str = f"{pf['accuracy']:.1%}" if pf["n_with_gt"] > 0 else "N/A"
            lines.append(
                f"  {slot:<20} {pf['n_extracted']:>6}/{pf['n_total']:<4}"
                f" {pf['n_correct']:>6}/{pf['n_with_gt']:<4}"
                f" {acc_str:>9}"
            )

        # Classification reports
        for slot in (
            "severity", "peak_q_bin", "area_bin",
            "volume_tier", "rising_limb_bin", "lag_time_bin", "deep_hazard_bin", "recession_bin"
        ):
            if slot in report["classification"]:
                cm = report["classification"][slot]
                lines.append(f"\n  Classification: {slot}")
                lines.append(f"  {'Category':<22} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Support':>8}")
                lines.append("  " + "-" * 50)
                for cat, m in cm.items():
                    lines.append(
                        f"  {cat:<22} {m['precision']:>6.2f} {m['recall']:>6.2f}"
                        f" {m['f1']:>6.2f} {m['support']:>8}"
                    )

        lines.append("\n" + "=" * 72)
        return "\n".join(lines)


# ??????????????????????????????????????????????????????????????????????
# 4. SMOKE TEST:  python -m scripts.fact_evaluator
# ??????????????????????????????????????????????????????????????????????
if __name__ == "__main__":
    import torch
    from scripts.config import DATA_DIR

    print("Loading dataset...")
    data = torch.load(DATA_DIR / "processed_dataset.pt", weights_only=False)
    records = data["records"]

    evaluator = FactEvaluator()

    # ?? Test 1: Perfect reproduction (use reference text as "generated") ??
    print("\n--- Test 1: Perfect Match (generated = reference) ---")
    gen_texts = [r["binned_description"] for r in records]
    gt_facts = [r["ground_truth_facts"] for r in records]
    ref_texts = [r["binned_description"] for r in records]

    report = evaluator.evaluate_batch(gen_texts, gt_facts, ref_texts)
    print(evaluator.format_report(report))

    # ?? Test 2: Completely wrong (swap all descriptions) ??
    print("\n--- Test 2: All Wrong (shifted by 1) ---")
    gen_shifted = gen_texts[1:] + gen_texts[:1]
    report2 = evaluator.evaluate_batch(gen_shifted, gt_facts, ref_texts)
    print(f"  Fact Accuracy (shifted): {report2['overall']['fact_accuracy']:.1%}")
    print(f"  Hallucination Rate:      {report2['overall']['hallucination_rate']:.1%}")

    # ?? Test 3: Malformed / empty output ??
    print("\n--- Test 3: Empty/Garbage Output ---")
    garbage = ["flood water bad rain falling heavy damage"] * len(records)
    report3 = evaluator.evaluate_batch(garbage, gt_facts, ref_texts)
    print(f"  Extraction Rate: {report3['overall']['extraction_rate']:.1%}")
    print(f"  Fact Accuracy:   {report3['overall']['fact_accuracy']:.1%}")

    # ?? Test 4: Single sample detailed ??
    print("\n--- Test 4: Single Sample Detail ---")
    sample = records[0]
    result = evaluator.evaluate_single(
        sample["binned_description"], sample["ground_truth_facts"], sample["binned_description"]
    )
    for slot, info in result.items():
        status = "OK" if info["correct"] else ("WRONG" if info["extracted"] else "MISS")
        print(f"  {slot:<20} pred={str(info['pred']):<24} gt={str(info['gt']):<24} {status}")
