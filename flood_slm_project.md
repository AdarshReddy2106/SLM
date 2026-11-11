# 🌊 From-Scratch Multimodal Flood SLM — Project Setup

This project builds a **from-scratch Small Language Model (SLM)** in pure PyTorch, completely trained on domain-specific flood inundation maps and discharge hydrograph time-series data without using any external pretrained Hugging Face models or checkpoints.

---

## 📁 Clean Project Structure

```
SLM/
├── data/                                 ← Master datasets & manifests
│   ├── manifest.csv                      ← Master manifest (100 samples with continuous Q & depth stats)
│   ├── manifest.jsonl                    ← JSONL version of the master manifest
│   └── discharge_timeseries.csv          ← Wide-format hourly discharge time-series
│
├── BTP_FLOOD_DATA/                        ← Raw flood-depth JPEG maps & hydrographs (10 years × 10 plans)
│   ├── year1/ … year10/                  ← 10 years × 10 plans = 100 maps
│   └── classes.jpg                       ← Water-depth class legend
│
├── scripts/                              ← Step-by-step implementation modules
│   ├── __init__.py                       ← Package marker
│   ├── build_manifest.py                 ← Data ingestion (Excel + image classification → manifest)
│   ├── config.py                         ← [Empty] Architecture & training hyperparameters
│   ├── tokenizer.py                      ← [Empty] Custom domain tokenizer (text & palette)
│   ├── model.py                          ← [Empty] Pure PyTorch from-scratch Multimodal Transformer
│   ├── prepare_dataset.py                ← [Empty] Train/val/test data formatting & tensors
│   └── train.py                          ← [Empty] PyTorch training loop & evaluation
│
├── models/                               ← Saved model checkpoints (empty)
├── logs/                                 ← Training metrics & TensorBoard logs (empty)
├── notebooks/                            ← Exploratory & evaluation notebooks
│
├── Inputs_graphs.xlsx                    ← Raw hourly hydrograph discharge data
├── manifest.csv                          ← Master manifest copy
├── discharge_timeseries.csv              ← Wide-format discharge copy
├── flood_image_tokenization (1).ipynb    ← Reference notebook for image tokenization experiments
└── flood_slm_project.md                  ← This project roadmap
```

---

## 🌊 Water Depth Classes

| Class | Depth Range | Colour | Description |
|---|---|---|---|
| **White** | **< 0.1 m** | White | Unflooded / dry / negligible depth |
| **Class 1** | **0.1 – 0.5 m** | Green | Shallow flooding |
| **Class 2** | 0.5 – 1.0 m | Cyan | Moderate depth |
| **Class 3** | 1.0 – 2.0 m | Blue | Deep flooding |
| **Class 4** | 2.0 – 3.0 m | Purple | Very deep |
| **Class 5** | ≥ 3.0 m | Red | Extremely deep |

---

## 🛠️ Step-by-Step Implementation Roadmap

We will write each component step by step:

1. **Step 1: Configuration ([`scripts/config.py`](file:///d:/ACADEMICS/SEM%207/SLM/scripts/config.py))**  
   Define model dimensions (`n_embd`, `n_head`, `n_layer`, `block_size`), tokenization specs, and training hyperparameters.

2. **Step 2: Tokenization ([`scripts/tokenizer.py`](file:///d:/ACADEMICS/SEM%207/SLM/scripts/tokenizer.py))**  
   Implement domain tokenizers for:
   - Text (flood vocabulary tokens).
   - Image palette/patch representation.
   - Continuous hydrograph embeddings.

3. **Step 3: Model Architecture ([`scripts/model.py`](file:///d:/ACADEMICS/SEM%207/SLM/scripts/model.py))**  
   Implement the pure PyTorch Decoder Transformer:
   - Causal Multi-Head Self-Attention.
   - MLP / Feed-Forward layer (GELU/SwiGLU).
   - Transformer Block with pre-normalization (RMSNorm/LayerNorm).
   - Multimodal input fusion (Image tokens + Hydrograph tokens + Text tokens).

4. **Step 4: Dataset & DataLoader ([`scripts/prepare_dataset.py`](file:///d:/ACADEMICS/SEM%207/SLM/scripts/prepare_dataset.py))**  
   Convert `manifest.csv` into PyTorch `Dataset` and `DataLoader` batches.

5. **Step 5: Training Loop ([`scripts/train.py`](file:///d:/ACADEMICS/SEM%207/SLM/scripts/train.py))**  
   Implement the pure PyTorch training loop with loss tracking, gradient clipping, validation checks, and text generation.
