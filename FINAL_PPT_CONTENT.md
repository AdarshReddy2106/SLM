# BTP Final Evaluation — Slide Content

The structure follows the reference deck: Problem → Setup → Prior work vs ours → What we built → Method → Experiments → Results → Ablations → Work done → Conclusion → Appendix.
Every number below comes from the H100 run (`logs/flood_slm_train_94794.out`, `logs/evaluation_report_94794.md`) or from the code.
**Visual:** says what to put on the slide. **Say:** is a one-line speaker note.

---

## Slide 1 — Title

**A Multimodal Small Language Model for Automatic Flood Reports**
*Turning flood maps and river-flow data into plain-language flood assessments*

DS4130 BTP Final Evaluation
Kotha Adarsh Reddy (102301018) · Konduru Saideep (112301018)
IIT Palakkad · Guide: Dr. Abhinandan S P
November 2026

---

## Slide 2 — Roadmap

1. The problem, and why a new tool is needed
2. Task definition: what goes in and what comes out
3. What changed since the mid-sem (and why)
4. Prior approaches vs. our contribution
5. What we built: data pipeline, model, training, evaluation
6. Experimental setup
7. Results: all inputs, image only, flow only
8. Analysis, limitations, conclusion

---

## Slide 3 — The Problem: Flood Data Is Hard to Read Quickly

- A flood simulation produces two outputs:
  - a **flood-depth map** (a colour-coded image showing where water is and how deep)
  - a **hydrograph** (a curve of river discharge over time)
- Turning these into an actionable statement, such as *"high-severity flood, deep water in the central midstream region"*, needs a hydrology expert to read both.
- In an emergency:
  - experts are scarce and decisions must be quick
  - one of the two inputs is often **missing** (no map yet, or a sensor has failed)
- **Goal:** automatically produce a **short, factual, plain-English flood report** from whatever data is available.

**Visual:** one flood map (`BTP_FLOOD_DATA/year1/plan1/plan1.jpeg`) next to its hydrograph, with an arrow to the sentence "This is a high flood event…".
**Say:** "Our system reads the same two things a hydrologist reads, and writes the summary a hydrologist would write."

---

## Slide 4 — The Prediction Task (Clearly Defined)

| | |
|---|---|
| **Input 1** | Flood-depth map, 6 depth classes (dry, 0.1–0.5 m, 0.5–1 m, 1–2 m, 2–3 m, ≥3 m) |
| **Input 2** | Hourly river-discharge hydrograph (~168 hours) |
| **Output** | A structured flood report in English |

**The model must get 10 facts right in every report:**

| Fact | Possible values |
|---|---|
| Severity | low / moderate / high / severe / extreme |
| Peak discharge | very low → extreme |
| Flooded area | minimal / moderate / extensive / severe |
| Dominant depth | shallow → extreme |
| Runoff volume, rising-limb speed, lag time | low/moderate/high, gradual/moderate/rapid, … |
| Extreme-depth (class 5) and very-deep (class 4) coverage | negligible → widespread |
| Location of deepest water | e.g. "central midstream" |

**Example output (test sample, year 10, plan 1):**
> "this is a high flood event. the peak river discharge is moderate. … inundation extent across the basin is moderate. the dominant water depth across flooded zones is deep (1.0–2.0 m). widespread class five extreme depths … are concentrated in the central midstream sector."

**Say:** "So this is really a *multi-fact prediction* task. The output is text, but every sentence encodes a checkable fact."

---

## Slide 5 — What Changed Since the Mid-Sem (Addressing the Feedback)

| Mid-sem feedback | What we did |
|---|---|
| "Presentation felt like a tutorial; why explain the transformer?" | Removed all tutorial content. This deck covers only **our** design. |
| "How is the Shakespeare dataset related?" | It was only a sanity check of the training loop. It is **not part of the final system** and has been dropped. |
| "Objective unclear: how is text going to image, and why?" | We **reversed the direction**. The task is now **image + flow data → text report**, which is the useful direction for decision-makers. |
| "Why k-means clustering with K = 16?" | Removed. The maps already have **6 known legend colours**, so each pixel is mapped directly to its depth class. No clustering needed. |
| "Prediction task unclear" | Explicit inputs, outputs and 10 measurable facts (Slide 4). |
| "Technical novelty and results are limited" | Full multimodal model coded from scratch, robustness to missing inputs, fact-level evaluation on held-out data (Slides 9–18). |

**Say:** "We took every comment seriously. The biggest change is the direction of the task."

---

## Slide 6 — Why a Language Model, and Why Not Conventional CV?

**Conventional computer-vision approach** (CNN/U-Net segmentation or a classifier):
- outputs a label or a mask, e.g. "severity = high"
- uses **only the image**; it cannot combine the map with the river-flow time series
- needs a separate model per question (severity, area, depth, …)

**Our approach (one multimodal SLM):**
- **one model** answers all 10 facts together, as a readable report
- **fuses two different data types**: a 2-D map and a 1-D time series
- **keeps working when one input is missing** (Slide 11)
- outputs **text**, which can go straight into an alert, SMS or bulletin with no expert in the loop

| | CV classifier | Our SLM |
|---|---|---|
| Inputs | Image only | Image + hydrograph |
| Output | One label / mask | 10 facts in a sentence |
| Missing input | Fails | Degrades gracefully |
| Readable by non-experts | No | Yes |

---

## Slide 7 — Why Build Our Own SLM Instead of Using an Existing One?

**Existing SLMs (Phi, TinyLlama, Gemma) do not fit this task:**
- They accept **text and RGB photos**, not a **depth-class grid** or a **discharge time series**.
- Their vocabulary has 30k–250k general tokens, so they can produce **hallucinated numbers and words** in a safety-critical report.
- They are 1–7 billion parameters and need large GPUs. Fine-tuning them on 80 samples would overfit badly.

**Our design choices:**
- **Domain closed vocabulary: only 82 tokens.** The model can only say things a flood report should say.
- **Custom encoders** for the flood map and the hydrograph, built into the model (Slide 10)
- **~88M parameters**, trained in about 11 minutes on one GPU
- **Fully offline.** No external API or pretrained checkpoint is needed, so it can run at a control room.

**Say:** "'From scratch' here is not reinventing GPT; it is because no existing SLM can read a hydrograph."

---

## Slide 8 — Prior Work vs Our Contribution

| Aspect | Prior / conventional | Our work |
|---|---|---|
| Flood assessment | Expert reads maps by hand, or CV models output labels | Automatic natural-language report |
| Inputs | Single modality (image **or** gauge data) | **Joint** map + hydrograph |
| Missing data | Usually not handled | **Modality dropout** plus learned "missing" tokens |
| Output reliability | Free text can hallucinate | **Closed vocabulary** and **fact-level checking** |
| Evaluation | Loss only | **Per-fact accuracy, hallucination rate, F1**, per input scenario |

---

## Slide 9 — What We Built (Overview)

| Data and pipeline | Model and evaluation |
|---|---|
| Flood dataset: 10 years × 10 plans = **100 scenarios** | Multimodal decoder-only SLM (pure PyTorch) |
| Map → 6 depth classes → 16×16 grid | Image encoder (256 tokens) and hydro encoder (64 tokens) |
| Hydrograph → resampled to 128 steps plus 8 summary features | Modality dropout for missing-input robustness |
| Automatic labelling: 10 facts per scenario | Confidence head for uncertainty |
| Closed 82-token vocabulary | Fact extractor: accuracy, hallucination, F1 |
| Year-wise split (no data leakage) | 6-test robustness suite |

**Code:** ~4,600 lines across `scripts/` and `tests/`.

**Visual:** a pipeline diagram: Raw map + Excel hydrograph → Preprocess → FloodSLM → Report → Fact checker.

---

## Slide 10 — Step 1: Turning Raw Data into Model Inputs

**Flood map (image):**
1. Crop to the river catchment (remove legend and borders).
2. Each pixel → one of **6 depth classes** by nearest legend colour (white = dry).
3. Divide into a **16 × 16 grid**. Each cell stores its deepest class and the fraction flooded.
4. Result: **256 "map tokens"**, each knowing its row and column (where on the map it is).

**Hydrograph (river flow):**
1. Resample the ~168 hourly values to **128 steps** and normalise.
2. Compute **8 summary features**: peak flow, mean, base flow, volume, duration, time-to-peak, rising rate, recession rate.
3. A small 1-D convolution compresses this to **64 "flow tokens"**.

**Visual:** map → coloured 16×16 grid; curve → 64 bars.
**Say:** "The image becomes a grid of depth codes, and the time series becomes a short sequence. Now both look like 'words' to the model."

---

## Slide 11 — Step 2: The FloodSLM Model

```
[BOS] [IMG_START] 256 map tokens [IMG_END] [HYDRO_START] 64 flow tokens [HYDRO_END] [DESC] → report words … [EOS]
```

- **One shared decoder:** 12 layers, 768 dimensions, 12 heads, **88.0M parameters**
- Report words are generated one at a time, conditioned on the map and flow tokens.
- **Loss is computed only on the report text.** The model is trained to *describe*, not to copy its inputs.
- **Confidence head:** a small extra output that scores how sure the model is about each word.
- **Banned tokens:** the model cannot emit structural or special tokens inside a report.

**Visual:** block diagram with two encoders feeding one decoder, plus the confidence head on the side.

---

## Slide 12 — Step 3: Robustness to Missing Inputs (Key Novelty)

**Problem:** in a real flood, the map or the gauge data may not be available.

**Our solution: modality dropout during training**
- For each training sample:
  - 20% of the time, **hide the map**
  - 20% of the time, **hide the hydrograph**
  - 60% of the time, give **both**
- Hidden inputs are replaced by a **learned "missing" embedding**, not zeros. The model knows the data is absent, not that the river is empty.
- The training log confirms the split: **Both 60.0% · Image-only 20.1% · Hydro-only 19.9%**.

**Result:** one trained model serves **three deployment scenarios**: both inputs, map only, or flow only.

**Say:** "Zero-filling would tell the model 'there was no water'. A learned missing-token tells it 'we don't know'."

---

## Slide 13 — Step 4: Fact-Based Evaluation

Low loss does not guarantee a correct report, so we built a **fact extractor**:

1. The model generates a report for an **unseen** test scenario.
2. The extractor reads the text and pulls out the 10 facts.
3. Each fact is compared with the ground truth computed from the raw data.

**Metrics:**
- **Fact accuracy:** % of facts stated correctly
- **Hallucination rate:** % of facts stated incorrectly
- **Per-fact precision, recall and F1**
- **Confidence:** the model's own certainty score

---

## Slide 14 — Experimental Setup

| Item | Value |
|---|---|
| Dataset | 100 flood scenarios (10 years × 10 discharge plans), Adyar/Thiruneermalai catchment |
| Split | **By year**: Train = years 1–8 (80), Val = year 9 (10), **Test = year 10 (10)** |
| Hardware | NVIDIA H100 (80 GB), IIT Palakkad *madhava* cluster |
| Model | 12 layers · 768 dim · 12 heads · 88.0M params · vocab 82 domain tokens |
| Optimiser | AdamW, LR 3e-4 → 3e-5 cosine, warm-up 100, weight decay 0.1, grad-clip 1.0 |
| Batch | 16 × 2 accumulation = 32 effective |
| Training | 2,000 iterations, **~11 minutes** total (data prep + training + evaluation) |
| Modality dropout | p = 0.20 |

**Say:** "The year-wise split means the test year is completely unseen, so there is no leakage between similar plans of the same year."

---

## Slide 15 — Training Behaviour

- Training loss drops from **7.82 → ~0.001**, so the model fits the training reports almost perfectly.
- **Best validation loss is 0.1415 at step 200.** After that, validation loss rises, which is overfitting on 80 samples.
- We keep the **best checkpoint** (early stopping), not the last one.

| Step | Val (Both) | Val (Image only) | Val (Hydro only) | Mean |
|---|---|---|---|---|
| 100 | 0.203 | 0.272 | 0.213 | 0.229 |
| **200** | **0.078** | **0.176** | **0.171** | **0.142** ← best |
| 1000 | 0.127 | 0.211 | 0.393 | 0.243 |
| 2000 | 0.477 | 0.351 | 0.806 | 0.545 |

**Visual:** line plot of the three validation curves over steps, with the best checkpoint marked.
**Say:** "With 80 samples, overfitting is expected. Early stopping on a held-out year handles it."

---

## Slide 16 — Main Results: Held-Out Test Year (Year 10)

| Scenario | Fact Acc | Hallucination | Severity | Peak Q | Flooded Area |
|---|---|---|---|---|---|
| **Both inputs** | **90.0%** | **10.0%** | 80% | **90%** | **100%** |
| Image only | 77.0% | 23.0% | 100% | 80% | **100%** |
| Hydro only | 82.0% | 18.0% | 60% | 80% | 40% |

**Takeaways:**
- With both inputs, **9 of 10 facts are correct** on a year the model never saw.
- Removing one input **degrades** accuracy but does not break the model.
- Each modality protects the facts it naturally carries (next slide).

**Visual:** grouped bar chart with Fact Acc per scenario.

---

## Slide 17 — Per-Fact Results (Both Inputs)

| Fact | Accuracy |
|---|---|
| Flooded area | 100% |
| Dominant depth | 100% |
| Lag time | 100% |
| Class-5 / class-4 coverage | 100% / 100% |
| Location of deep water | 100% |
| Peak discharge | 90% (macro-F1 0.92) |
| Severity | 80% (macro-F1 0.94) |
| Runoff volume | 70% |
| Rising-limb speed | 60% |

**Insight:** spatial facts are learned perfectly. The weakest facts (volume, rising-limb speed) depend on **fine detail in the flow curve**, where our hydrograph encoder is the bottleneck.

---

## Slide 18 — Graceful Degradation: Each Input Protects Its Own Facts

| Scenario | Stays reliable | Degrades |
|---|---|---|
| Both | All facts | — |
| **Map only** (no flow data) | Flooded area **100%**, depth, location | Peak flow 90% → 80% |
| **Flow only** (no map) | Peak flow **80%**, timing | Flooded area 100% → **40%** |

- The model has learned **which input carries which information**. It does not just memorise reports.
- This is the behaviour we want from a field tool: partial data still gives partial, sensible answers.

**Visual:** two-column "traffic light" chart (green = resilient, amber = degraded).

---

## Slide 19 — Improvement Over Our Earlier Run

| Metric (both inputs, test year) | Earlier run (#92652) | Final run (#94794) |
|---|---|---|
| Facts per report | 4 | **10** |
| Fact accuracy | 85.0% | **90.0%** |
| Hallucination rate | 12.8% | **10.0%** |
| Peak-Q accuracy | 70% | **90%** |
| Flooded-area accuracy | 80% | **100%** |

The final model writes **2.5× more information per report** and is **more accurate**.

---

## Slide 20 — Limitations (Honest Assessment)

- **Small dataset:** 100 scenarios and only 10 test samples, so each test sample is worth 10% accuracy.
- **Class imbalance:** 66% of scenarios are "high" severity, and the "low" and "extreme" classes are absent from the test year.
- **Over-confident model:** mean confidence is ~0.99 even when wrong, so the low-confidence fallback never triggered. The confidence head needs calibration.
- **Labels are rule-based** (thresholds on discharge, area and depth), so the model learns expert rules, not observed damage.
- **Overfitting** after ~200 steps on 80 training samples.

---

## Slide 21 — Complete Work Done in This BTP

| Implementation | Experiments and analysis |
|---|---|
| Data ingestion: map colour → depth class, Excel → hydrograph | Training on H100 with year-wise split |
| Automatic 10-fact labelling and closed vocabulary | 3-scenario evaluation (both / image / hydro) |
| Image and hydrograph encoders | Per-fact accuracy, hallucination, P/R/F1 |
| Multimodal decoder with confidence head | Comparison of earlier vs final model |
| Modality dropout with learned missing tokens | Graceful-degradation analysis |
| Fact extractor, evaluator, 6 robustness unit tests | Reproducible SLURM job scripts |

---

## Slide 22 — Conclusion and Future Work

**Conclusion**
- Built a **from-scratch multimodal SLM** that reads a flood map and a river hydrograph and writes a **factual flood report**.
- **90% fact accuracy** on an unseen year, with reliable spatial facts (100%).
- **Works with missing inputs**: one model covers three real-world scenarios.

**Future work**
- More scenarios (more years and catchments), and balanced severity classes.
- **Calibrate the confidence head** so that uncertain reports are flagged.
- Stronger hydrograph encoder to improve volume and rising-limb accuracy.
- Compare against a rule-based baseline and a CNN classifier.
- Deploy as an offline tool that produces SMS/bulletin-ready alerts.

---

## Slide 23 — Appendix: Repository Coverage

- **Data:** `scripts/build_manifest.py` (ingestion and labelling), `scripts/prepare_dataset.py` (tensors and vocabulary)
- **Model:** `scripts/model.py` (encoders, decoder, confidence head), `scripts/config.py`
- **Training:** `scripts/train.py`, `scripts/dataset.py` (modality dropout)
- **Evaluation:** `scripts/evaluate.py`, `scripts/fact_evaluator.py`
- **Tests:** `tests/test_robustness.py` (dropout distribution, seed reproducibility, mixed batches, forward pass, generation, fallbacks)
- **Outputs:** `logs/flood_slm_train_94794.out`, `logs/evaluation_report_94794.md`

---

## Slide 24 — Thank You

Questions?

---

## Backup: Answers to Likely Questions

- **"Why upsampling in the FFN?"** It is not spatial upsampling. The feed-forward layer widens each token's vector (768 → 3072 → 768) to give the model room to compute non-linear features, then projects back. It is standard and not our contribution.
- **"Why not just use the rules that make the labels?"** The rules need *both* inputs to be complete and numeric. Our model gives a usable report when an input is missing, and produces readable text directly.
- **"Isn't 88M parameters too large for 80 samples?"** Yes, which is why we use early stopping and a year-wise validation set. A smaller model is a planned ablation.
