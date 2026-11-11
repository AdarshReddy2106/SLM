# 🌊 Multimodal Flood Small Language Model (Flood SLM)

A pure PyTorch, from-scratch decoder-only Multimodal Small Language Model trained on domain-specific flood inundation maps and hydrological discharge time-series data. Built without any external Hugging Face checkpoints or pretrained models.

The model is designed to be **robust to missing inputs**, supporting inference when both modalities are present, or when either satellite/map imagery or hydrological discharge is unavailable.

---

## 🌟 Key Architecture & Capabilities

1. **Independent Modality Encoders**:
   - **Image Encoder**: Downsamples discrete 6-class flood maps into a $16 \times 16$ spatial token grid (256 tokens) with learnable depth-class embeddings, fractional flooded densities, and 2D spatial positional encodings.
   - **Hydrograph Encoder**: Compresses 128 resampled hourly discharge timesteps via 1D strided convolutions into 64 temporal tokens, fused with an 8-feature summary vector (peak discharge, volume, duration, rising limb, etc.).
2. **Explicit Missing-Modality Embeddings & Gated Fusion**:
   - When a modality is missing, its prefix tokens are replaced by **dedicated learned missing-modality embeddings** rather than misleading zeros.
   - Learned per-modality gating dynamically balances image and hydrological feature contributions.
3. **Modality Dropout During Training**:
   - Configurable probability (`p_drop = 0.20` default):
     - $20\%$ Image dropped $\rightarrow$ Hydro-Only
     - $20\%$ Discharge dropped $\rightarrow$ Image-Only
     - $60\%$ Both modalities present
   - Preserves ground-truth targets while teaching the model to predict under incomplete input data.
   - Fully reproducible via configurable random seeds.
   - Frequency of each modality configuration is tracked and logged in real time.
4. **Uncertainty Estimation & Fallbacks**:
   - An auxiliary **Confidence Head** estimates prediction certainty per token and across the sequence.
   - Automatic triggers provide structured fallback responses when evidence is insufficient for reliable predictions (e.g. estimating peak discharge without a hydrograph or estimating spatial inundation without a map).

---

## 📁 Repository Structure

```
SLM/
├── data/
│   ├── manifest.csv               # Master manifest (100 samples)
│   ├── vocab.json                 # Domain closed vocabulary (546 tokens)
│   └── processed_dataset.pt       # Preprocessed tensor records
├── BTP_FLOOD_DATA/                # Raw flood inundation maps & hydrographs (10 years × 10 plans)
├── models/
│   └── checkpoints/               # Saved model checkpoints (.pt)
├── logs/                          # Training metrics & evaluation reports
├── scripts/
│   ├── config.py                  # Architecture & training hyperparameters
│   ├── tokenizer.py               # ClosedVocabulary domain tokenizer
│   ├── model.py                   # FloodSLM architecture & encoders
│   ├── dataset.py                 # FloodMultimodalDataset with Modality Dropout
│   ├── prepare_dataset.py         # Data preprocessing pipeline
│   ├── train.py                   # PyTorch training loop
│   └── evaluate.py                # Factual evaluation across all 3 scenarios
├── tests/
│   └── test_robustness.py         # End-to-end unit & robustness test suite
├── Inputs_graphs.xlsx             # Raw hydrograph discharge curves
└── README.md
```

---

## 🚀 Quickstart & Usage Guide

### 1. Preprocess Dataset & Build Vocabulary

Extracts map class grids, resamples hydrographs to 128 points, normalizes by training split statistics, and creates the closed vocabulary:

```bash
python -m scripts.prepare_dataset
```

### 2. Train with Modality Dropout

Train the model with configurable modality dropout, gradient accumulation, and scenario loss tracking:

```bash
python -m scripts.train \
  --modality_dropout_prob 0.20 \
  --batch_size 16 \
  --gradient_accumulation_steps 2 \
  --learning_rate 3e-4 \
  --max_iters 1000 \
  --eval_interval 100 \
  --seed 42
```

**Modality Dropout Console Log Example:**
```
Iter   50/1000 | Train Loss: 2.4820 | LR: 3.00e-04 | Modalities: [Both: 60.1%, Img-Only: 19.8%, Hydro-Only: 20.1%] | Speed: 4.31 it/s
Evaluating validation set across scenarios:
  Val Loss (Both):       2.3105
  Val Loss (Image Only): 2.3412
  Val Loss (Hydro Only): 2.3550
  Mean Across Scenarios: 2.3356
```

### 3. Downstream Factual Evaluation Across Scenarios

Evaluate the model against ground truth across all 3 scenarios (**Both Modalities**, **Image Only**, **Discharge Only**):

```bash
python -m scripts.evaluate \
  --checkpoint models/checkpoints/best_model.pt \
  --output_report logs/evaluation_report.md
```

**Evaluated Downstream Metrics**:
- **Severity Accuracy & Macro F1**: Classification of flood severity (`low`, `moderate`, `high`, `severe`, `extreme`).
- **Peak Q Bin Accuracy**: Categorization of peak river discharge (`very low`, `low`, `moderate`, `high`, `extreme`).
- **Area Bin Accuracy**: Inundation extent categorization (`minimal`, `moderate`, `extensive`, `severe`).
- **Mean Confidence & Low-Confidence Rate**: Sequence confidence and percentage of samples triggering uncertainty fallbacks.

### 4. Running the Robustness Test Suite

Run the full automated test suite verifying modality dropout distribution, seed reproducibility, mixed DataLoader batches, forward passes, generation, and uncertainty fallbacks:

```bash
python -m unittest tests/test_robustness.py
# Or with pytest:
python -m pytest tests/test_robustness.py -v
```

---

## 🔍 Graceful Degradation & Fallback Handling

| Modality Scenario | Resilient Facts | Degraded Facts | Uncertainty Fallback Behavior |
|---|---|---|---|
| **Both Modalities** | Severity, Peak Q, Extent, Depth | None | Full confidence; no fallback needed |
| **Image Only** (Discharge Missing) | Inundation Extent, Dominant Depth | Peak Q | Flags hydrograph absence; produces cautious peak flow estimate |
| **Discharge Only** (Image Missing) | Peak Discharge, Flow Timing | Spatial Extent, Localized Depth | Flags map absence; produces cautious inundation extent estimate |
| **Ambiguous / Insufficient Evidence** | Cautious baseline | Severity class | Triggers `[LOW CONFIDENCE]` warning and prompts for additional sensor data |

---

## 🧪 License & Academic Citation
Developed for domain-specific flood risk modeling and Small Language Model (SLM) research. Pure PyTorch implementation without external Hugging Face model dependencies.
