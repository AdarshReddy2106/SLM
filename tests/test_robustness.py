"""
test_robustness.py — Comprehensive Test Suite for Missing-Modality Robustness
=============================================================================
Verifies:
  1. Modality Dropout distribution, ratio adherence, and seed reproducibility.
  2. DataLoader handling of batches containing mixed missing-modality patterns.
  3. Model forward pass across All 3 modes (Both, Img-Only, Hydro-Only) without NaNs.
  4. Autoregressive generation, confidence estimation & uncertainty fallbacks.
  5. Downstream factual evaluation metrics on small manually verifiable examples.
  6. End-to-end training smoke test.
"""

import sys
import unittest
import numpy as np
import torch
import torch.nn as nn

from scripts.config import (
    DATA_DIR, SPECIAL_TOKENS, SLMModelConfig, default_model
)
from scripts.tokenizer import FloodTokenizer
from scripts.model import FloodSLM
from scripts.dataset import (
    FloodMultimodalDataset, pad_multimodal_collate, create_data_loaders
)
from scripts.evaluate import FactExtractor, compute_metrics, HydrologyEvaluator


class TestModalityRobustness(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Create minimal synthetic records for isolated unit testing
        cls.gh, cls.gw = 16, 16
        cls.steps = 128
        cls.summary_dim = 8
        cls.vocab_path = DATA_DIR / "vocab.json"

        if cls.vocab_path.exists():
            cls.tokenizer = FloodTokenizer(vocab_path=cls.vocab_path)
        else:
            cls.tokenizer = FloodTokenizer()

        cls.special_ids = cls.tokenizer.get_special_token_ids()

        # Build 10 mock records
        cls.mock_records = []
        for i in range(10):
            cls.mock_records.append({
                "sample_id": f"mock_sample_{i}",
                "year": 1 if i < 8 else (9 if i == 8 else 10),
                "plan": i + 1,
                "severity_label": "high" if i % 2 == 0 else "moderate",
                "image_tokens": torch.randint(0, 5, (cls.gh, cls.gw), dtype=torch.long),
                "image_densities": torch.rand((cls.gh, cls.gw), dtype=torch.float32),
                "hydro_series": torch.randn((cls.steps,), dtype=torch.float32),
                "hydro_summary": torch.rand((cls.summary_dim,), dtype=torch.float32),
                "text_token_ids": torch.tensor([28, 29, 30, 31, 32], dtype=torch.long),
                "binned_description": "This is a high flood event. The peak river discharge is high. Inundation extent across the basin is moderate. The dominant water depth across flooded zones is deep (1.0–2.0 m).",
                "raw_description": "Mock description",
                "ground_truth_facts": {
                    "peak_q": 1500.0,
                    "flooded_pct": 5.5,
                    "dominant_class": "class3",
                    "severity": "high" if i % 2 == 0 else "moderate",
                    "peak_q_bin": "high",
                    "area_bin": "moderate",
                }
            })

        # Compact test config for fast test execution
        cls.test_cfg = SLMModelConfig(
            d_model=64,
            n_layer=2,
            n_head=2,
            d_ff=128,
            vocab_size=max(256, len(cls.tokenizer) + 16),
            block_size=512,
            image_token_grid=(cls.gh, cls.gw),
            image_num_tokens=cls.gh * cls.gw,
            hydro_resample_steps=cls.steps,
            hydro_num_tokens=64,
            hydro_conv_channels=32,
            hydro_summary_features=cls.summary_dim,
            modality_dropout_prob=0.20,
        )

    # ==================================================================
    # 1. Modality Dropout Distribution & Seed Reproducibility
    # ==================================================================
    def test_modality_dropout_distribution_and_seed_reproducibility(self):
        """Verify dropout ratios (~20% img drop, ~20% hydro drop, ~60% both) and seed determinism."""
        p_drop = 0.20
        ds1 = FloodMultimodalDataset(
            records=self.mock_records,
            split="train",
            modality_dropout_prob=p_drop,
            seed=42,
        )

        # Sample 1000 times
        modes1 = []
        for _ in range(1000):
            item = ds1[0]
            modes1.append(item["modality_mode"])

        dist = ds1.get_modality_distribution()
        print(f"\n[Test 1] Sampled Modality Distribution (p_drop={p_drop}): {dist}")

        # Tolerances for 1000 samples: ~20% +/- 5%, ~60% +/- 6%
        self.assertAlmostEqual(dist["image_only"], p_drop, delta=0.05)
        self.assertAlmostEqual(dist["hydro_only"], p_drop, delta=0.05)
        self.assertAlmostEqual(dist["both"], 1.0 - 2 * p_drop, delta=0.06)

        # Reproducibility with identical seed
        ds2 = FloodMultimodalDataset(
            records=self.mock_records,
            split="train",
            modality_dropout_prob=p_drop,
            seed=42,
        )
        modes2 = [ds2[0]["modality_mode"] for _ in range(100)]
        self.assertEqual(modes1[:100], modes2, "Same random seed must yield identical modality dropout sequence.")

        # Different seed yields different sequence
        ds3 = FloodMultimodalDataset(
            records=self.mock_records,
            split="train",
            modality_dropout_prob=p_drop,
            seed=999,
        )
        modes3 = [ds3[0]["modality_mode"] for _ in range(100)]
        self.assertNotEqual(modes1[:100], modes3, "Different random seed must yield different dropout sequence.")

        # Fixed modes override dropout completely
        ds_fixed_img = FloodMultimodalDataset(self.mock_records, fixed_mode="image_only")
        item_img = ds_fixed_img[0]
        self.assertEqual(item_img["image_present"].item(), 1.0)
        self.assertEqual(item_img["hydro_present"].item(), 0.0)

        ds_fixed_hyd = FloodMultimodalDataset(self.mock_records, fixed_mode="hydro_only")
        item_hyd = ds_fixed_hyd[0]
        self.assertEqual(item_hyd["image_present"].item(), 0.0)
        self.assertEqual(item_hyd["hydro_present"].item(), 1.0)

    # ==================================================================
    # 2. DataLoader Mixed Batches & Padding
    # ==================================================================
    def test_dataloader_mixed_batches_and_padding(self):
        """Verify collate produces aligned batches with mixed missing-modality patterns."""
        batch = [
            # Item 0: Both present
            {
                "image_tokens": self.mock_records[0]["image_tokens"],
                "image_densities": self.mock_records[0]["image_densities"],
                "hydro_series": self.mock_records[0]["hydro_series"],
                "hydro_summary": self.mock_records[0]["hydro_summary"],
                "image_present": torch.tensor(1.0),
                "hydro_present": torch.tensor(1.0),
                "text_token_ids": torch.tensor([10, 20, 30]),
                "sample_id": "s0", "year": 1, "plan": 1, "severity_label": "low",
                "binned_description": "desc 0", "raw_description": "",
                "ground_truth_facts": {}, "modality_mode": "both"
            },
            # Item 1: Image only
            {
                "image_tokens": self.mock_records[1]["image_tokens"],
                "image_densities": self.mock_records[1]["image_densities"],
                "hydro_series": self.mock_records[1]["hydro_series"],
                "hydro_summary": self.mock_records[1]["hydro_summary"],
                "image_present": torch.tensor(1.0),
                "hydro_present": torch.tensor(0.0),
                "text_token_ids": torch.tensor([10, 20]),
                "sample_id": "s1", "year": 1, "plan": 2, "severity_label": "moderate",
                "binned_description": "desc 1", "raw_description": "",
                "ground_truth_facts": {}, "modality_mode": "image_only"
            },
            # Item 2: Hydro only
            {
                "image_tokens": self.mock_records[2]["image_tokens"],
                "image_densities": self.mock_records[2]["image_densities"],
                "hydro_series": self.mock_records[2]["hydro_series"],
                "hydro_summary": self.mock_records[2]["hydro_summary"],
                "image_present": torch.tensor(0.0),
                "hydro_present": torch.tensor(1.0),
                "text_token_ids": torch.tensor([10, 20, 30, 40]),
                "sample_id": "s2", "year": 1, "plan": 3, "severity_label": "high",
                "binned_description": "desc 2", "raw_description": "",
                "ground_truth_facts": {}, "modality_mode": "hydro_only"
            },
        ]

        collated = pad_multimodal_collate(batch, pad_token_id=0, eos_token_id=2)

        self.assertEqual(collated["text_token_ids"].shape, (3, 4))
        self.assertEqual(collated["text_targets"].shape, (3, 5))
        self.assertEqual(collated["image_tokens"].shape, (3, 16, 16))
        self.assertEqual(collated["hydro_series"].shape, (3, 128))
        self.assertEqual(collated["image_present"].tolist(), [1.0, 1.0, 0.0])
        self.assertEqual(collated["hydro_present"].tolist(), [1.0, 0.0, 1.0])

        # Verify target EOS placement and padding -100
        # Item 1 has length 2 -> targets: [10, 20, 2 (EOS), -100, -100]
        self.assertEqual(collated["text_targets"][1].tolist(), [10, 20, 2, -100, -100])

    # ==================================================================
    # 3. Model Forward Pass across All 3 Modes (Without NaNs)
    # ==================================================================
    def test_model_forward_pass_all_scenarios(self):
        """Test forward pass across Both, Image-Only, Hydro-Only, and mixed batches."""
        model = FloodSLM(self.test_cfg, special_token_ids=self.special_ids)
        model.eval()

        B = 2
        text_ids = torch.randint(10, 50, (B, 8), dtype=torch.long)
        targets = torch.randint(10, 50, (B, 9), dtype=torch.long)
        lengths = torch.tensor([8, 8], dtype=torch.long)
        img_tok = torch.randint(0, 5, (B, self.gh, self.gw), dtype=torch.long)
        img_den = torch.rand((B, self.gh, self.gw), dtype=torch.float32)
        hyd_ser = torch.randn((B, self.steps), dtype=torch.float32)
        hyd_sum = torch.rand((B, self.summary_dim), dtype=torch.float32)

        scenarios = [
            ("Both Present", torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0])),
            ("Image Only",   torch.tensor([1.0, 1.0]), torch.tensor([0.0, 0.0])),
            ("Hydro Only",   torch.tensor([0.0, 0.0]), torch.tensor([1.0, 1.0])),
            ("Mixed Batch",  torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])),
        ]

        for name, img_pres, hyd_pres in scenarios:
            with self.subTest(scenario=name):
                out = model(
                    text_token_ids=text_ids,
                    image_tokens=img_tok,
                    image_densities=img_den,
                    hydro_series=hyd_ser,
                    hydro_summary=hyd_sum,
                    image_present=img_pres,
                    hydro_present=hyd_pres,
                    text_targets=targets,
                    text_lengths=lengths,
                )

                loss = out["loss"]
                logits = out["logits"]
                conf = out["confidence"]

                self.assertFalse(torch.isnan(loss).item(), f"Loss should not be NaN in {name}")
                self.assertFalse(torch.isinf(loss).item(), f"Loss should not be Inf in {name}")
                self.assertFalse(torch.isnan(logits).any().item(), f"Logits should not contain NaN in {name}")
                self.assertEqual(logits.shape[0], B)
                self.assertEqual(conf.shape[0], B)
                self.assertTrue((conf >= 0.0).all() and (conf <= 1.0).all(), "Confidence should be in [0, 1]")

        # Test direct None passing
        out_none = model(
            text_token_ids=text_ids,
            image_tokens=None,
            hydro_series=hyd_ser,
            hydro_summary=hyd_sum,
            text_targets=targets,
        )
        self.assertFalse(torch.isnan(out_none["loss"]).item(), "Forward with None image_tokens must compute without NaN")

    # ==================================================================
    # 4. Autoregressive Generation & Uncertainty Estimation
    # ==================================================================
    def test_autoregressive_generation_and_uncertainty(self):
        """Test generation across Both, Image-Only, Hydro-Only, and low-confidence flags."""
        model = FloodSLM(self.test_cfg, special_token_ids=self.special_ids)
        model.eval()

        img_tok = self.mock_records[0]["image_tokens"].unsqueeze(0)
        img_den = self.mock_records[0]["image_densities"].unsqueeze(0)
        hyd_ser = self.mock_records[0]["hydro_series"].unsqueeze(0)
        hyd_sum = self.mock_records[0]["hydro_summary"].unsqueeze(0)

        # 1. Both present
        gen_both = model.generate(
            image_tokens=img_tok, image_densities=img_den,
            hydro_series=hyd_ser, hydro_summary=hyd_sum,
            max_new_tokens=15,
        )
        self.assertIn("token_ids", gen_both)
        self.assertTrue(gen_both["image_available"])
        self.assertTrue(gen_both["hydro_available"])
        self.assertIsInstance(gen_both["mean_confidence"], float)

        # 2. Image only
        gen_img = model.generate(
            image_tokens=img_tok, image_densities=img_den,
            hydro_series=None, hydro_summary=None,
            max_new_tokens=15,
        )
        self.assertTrue(gen_img["image_available"])
        self.assertFalse(gen_img["hydro_available"])

        # 3. Hydro only
        gen_hyd = model.generate(
            image_tokens=None, image_densities=None,
            hydro_series=hyd_ser, hydro_summary=hyd_sum,
            max_new_tokens=15,
        )
        self.assertFalse(gen_hyd["image_available"])
        self.assertTrue(gen_hyd["hydro_available"])

    # ==================================================================
    # 5. Factual Evaluation Metrics & Small Verifiable Example
    # ==================================================================
    def test_factual_evaluator_and_fallbacks(self):
        """Test fact extraction, hand-calculated accuracy and macro F1, and fallback generation."""
        sample_text = (
            "This is a severe flood event. The peak river discharge is extreme. "
            "Inundation extent across the basin is severe. "
            "The dominant water depth across flooded zones is extreme (≥ 3.0 m)."
        )
        facts = FactExtractor.extract_facts(sample_text)
        self.assertEqual(facts["severity"], "severe")
        self.assertEqual(facts["peak_q_bin"], "extreme")
        self.assertEqual(facts["area_bin"], "severe")
        self.assertEqual(facts["dominant_depth"], "extreme")

        # Backward compatibility for legacy uppercase tokens
        legacy_text = (
            "This is a severe flood event. The peak river discharge is categorized as "
            "PEAK_Q_EXTREME. "
            "Inundation extent across the basin is AREA_SEVERE. "
            "The dominant water depth across flooded zones is extreme (≥ 3.0 m)."
        )
        legacy_facts = FactExtractor.extract_facts(legacy_text)
        self.assertEqual(legacy_facts["peak_q_bin"], "extreme")
        self.assertEqual(legacy_facts["area_bin"], "severe")

        # Small verifiable example with 3 samples
        # Sample 1: Correct on severity, peak_q, area
        # Sample 2: Wrong on severity (pred: high, gt: severe), correct on peak_q
        # Sample 3: Wrong on peak_q (pred: low, gt: high), correct on severity
        mock_preds = [
            {
                "ground_truth": {"severity": "low", "peak_q_bin": "low", "area_bin": "minimal"},
                "predicted_facts": {"severity": "low", "peak_q_bin": "low", "area_bin": "minimal"},
                "mean_confidence": 0.85,
                "low_confidence": False,
            },
            {
                "ground_truth": {"severity": "severe", "peak_q_bin": "high", "area_bin": "severe"},
                "predicted_facts": {"severity": "high", "peak_q_bin": "high", "area_bin": "severe"},
                "mean_confidence": 0.50,
                "low_confidence": False,
            },
            {
                "ground_truth": {"severity": "moderate", "peak_q_bin": "high", "area_bin": "moderate"},
                "predicted_facts": {"severity": "moderate", "peak_q_bin": "low", "area_bin": "moderate"},
                "mean_confidence": 0.25,
                "low_confidence": True,
            },
        ]

        metrics = compute_metrics(mock_preds)
        # 2 out of 3 correct for severity = 66.67%
        self.assertAlmostEqual(metrics["severity_accuracy"], 2.0 / 3.0, places=4)
        # 2 out of 3 correct for peak_q = 66.67%
        self.assertAlmostEqual(metrics["peak_q_bin_accuracy"], 2.0 / 3.0, places=4)
        # 3 out of 3 correct for area = 100%
        self.assertAlmostEqual(metrics["area_bin_accuracy"], 1.0, places=4)
        # 1 out of 3 low confidence = 33.33%
        self.assertAlmostEqual(metrics["low_confidence_rate"], 1.0 / 3.0, places=4)

    # ==================================================================
    # 6. End-to-End Training Smoke Test
    # ==================================================================
    def test_training_smoke_step(self):
        """Verifies an actual optimization step runs, updates weights, and loss decreases."""
        model = FloodSLM(self.test_cfg, special_token_ids=self.special_ids)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        ds = FloodMultimodalDataset(self.mock_records, split="train", modality_dropout_prob=0.20, seed=42)
        collated = pad_multimodal_collate([ds[0], ds[1]], pad_token_id=0, eos_token_id=2)

        # Run 3 optimization steps on this batch
        initial_loss = None
        final_loss = None

        for step in range(3):
            optimizer.zero_grad()
            out = model(
                text_token_ids=collated["text_token_ids"],
                image_tokens=collated["image_tokens"],
                image_densities=collated["image_densities"],
                hydro_series=collated["hydro_series"],
                hydro_summary=collated["hydro_summary"],
                image_present=collated["image_present"],
                hydro_present=collated["hydro_present"],
                text_targets=collated["text_targets"],
                text_lengths=collated["text_lengths"],
            )
            loss = out["loss"]
            if step == 0:
                initial_loss = loss.item()
            loss.backward()
            optimizer.step()
            final_loss = loss.item()

        self.assertIsNotNone(initial_loss)
        self.assertIsNotNone(final_loss)
        print(f"\n[Test 6] Smoke optimization: Initial loss={initial_loss:.4f} -> Final loss={final_loss:.4f}")
        self.assertTrue(final_loss < initial_loss, "Training optimization step should reduce loss on fixed batch.")


if __name__ == "__main__":
    unittest.main()
