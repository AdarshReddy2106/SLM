# Multimodal Flood Small Language Model (FloodSLM)

A pure PyTorch, from-scratch multimodal Small Language Model (SLM) designed for hydrological risk assessment, flood hazard reasoning, and automated emergency telemetry generation. The model directly ingests high-resolution 2D spatial flood inundation maps and 1D discharge time-series hydrographs, producing structured natural-language reports alongside calibrated uncertainty metrics.

The entire architecture is implemented from foundational deep learning primitives without external Hugging Face checkpoints, pretrained backbones, or cloud API dependencies. It features native support for incomplete sensor scenarios via learned missing-modality embeddings and stochastic modality dropout.

---

## Architectural Overview

FloodSLM is built as an 87.12-million parameter causal Transformer decoder. Rather than using separate cross-attention projection networks, it employs a Prefix-Prompt Embedding architecture: continuous spatial and temporal representations are projected directly into the model's primary embedding space and prepended to the causal sequence.

```
+--------------------------------------------------------------------------------------------------+
|                                      MULTIMODAL INPUT SEQUENCE                                   |
|                                                                                                  |
|  [BOS]   [IMG_START]  [Image Tokens: 256]  [IMG_END]  [HYD_START]  [Hydro Tokens: 64]  [HYD_END] |
|    |          |                |               |           |                |              |     |
|  pos 0      pos 1          pos 2..257       pos 258     pos 259        pos 260..323     pos 324  |
+----+----------+----------------+---------------+-----------+----------------+--------------+-----+
     |          |                |               |           |                |              |
     +----------+----------------+---------------+-----------+----------------+--------------+
                                                 |
                                                 v
                     +-------------------------------------------------------+
                     |         Causal Transformer Decoder (12 Layers)        |
                     |   d_model = 768, n_head = 12, d_ff = 3072, Pre-LN    |
                     +---------------------------+---------------------------+
                                                 |
                         +-----------------------+-----------------------+
                         |                                               |
                         v                                               v
       +-----------------------------------+           +-----------------------------------+
       |          LM Output Head           |           |          Confidence Head          |
       |  Weight-tied with Token Embedding |           |    Auxiliary Epistemic Scorer     |
       |   Output: Next-Token Probabilities|           |   Output: Certainty Score in [0, 1|
       +-----------------+-----------------+           +-----------------+-----------------+
                         |                                               |
                         v                                               v
            [DESC_START] -> Text Generation              Per-Token / Sequence Confidence
```

### Core Architecture Specifications

| Parameter | Specification | Details |
|---|---|---|
| Total Parameters | 87,124,609 (~87.12M) | 100% trainable, zero pretrained weights |
| Decoder Depth | 12 Layers | Pre-LayerNorm Transformer blocks |
| Hidden Dimension ($d_{\text{model}}$) | 768 | Internal representation width |
| Feedforward Dimension ($d_{\text{ff}}$) | 3072 | 4x expansion in MLP blocks |
| Attention Heads ($n_{\text{head}}$) | 12 | 64 dimensions per head, PyTorch SDPA |
| Context Window | 768 Tokens | Accommodates 325 prefix slots + 443 text tokens |
| Vocabulary Size | 848 Tokens | Domain-specific Byte-Pair Encoding (BPE) |
| Image Patch Tokens | 256 Tokens | $16 \times 16$ spatial patch grid |
| Hydrograph Tokens | 64 Tokens | Strided 1D convolution over 128 timesteps |
| Confidence Head | 147,841 Parameters | 2-layer MLP with Sigmoid activation |

---

## Modality Encoders

### 1. Flood Inundation Map Encoder (ImagePatchProjector)
- **Input**: 2D RGB flood maps cropped to the active catchment basin.
- **Quantization**: Pixels are mapped into 6 hydrological depth classes ($0$: Unflooded $<0.1\text{m}$, $1$: Shallow $0.1-0.5\text{m}$, $2$: Moderate $0.5-1.0\text{m}$, $3$: Deep $1.0-2.0\text{m}$, $4$: Very Deep $2.0-3.0\text{m}$, $5$: Extreme $\ge 3.0\text{m}$).
- **Patch Pooling**: The basin is partitioned into a $16 \times 16$ grid (256 patches). Each patch extracts the maximum depth class and the fractional flooded density.
- **Projection**: Computes depth class embeddings, linear density projections, and learned 2D Cartesian spatial coordinates (row and column embeddings), normalized via LayerNorm.

### 2. Discharge Hydrograph Encoder (HydroProjector)
- **Input**: Variable-duration discharge time-series $Q(t)$ resampled to 128 uniform hourly timesteps and standardized against training split statistics.
- **Temporal Feature Extraction**: A 2-stage 1D convolution pipeline (`Conv1d(1, 128, k=5)` followed by `Conv1d(128, 768, k=4, stride=2)`) compresses 128 timesteps into 64 temporal tokens.
- **Physical Summary Fusion**: A summary MLP projects 8 scalar hydraulic indicators (peak discharge, mean discharge, base flow, total runoff volume, hydrograph duration, time-to-peak, rising limb rate, and recession rate) and injects them across all 64 temporal tokens.
- **Positional Encoding**: Learnable 1D temporal position embeddings are added prior to LayerNorm.

### 3. Missing Modality Embeddings & Modality Dropout
When sensors fail, missing inputs are replaced with dedicated, learned continuous embedding vectors (`missing_image_token` and `missing_hydro_token`) rather than destructive zero-padding. During training, stochastic modality dropout is enforced:
- **60% Both Modalities Present**: Multimodal synergistic training.
- **20% Image Dropped**: Forces the model to extract hydraulic and hazard facts purely from the hydrograph.
- **20% Hydrograph Dropped**: Forces the model to infer peak discharge and wave properties purely from spatial inundation extent.

---

## Loss Formulation

The objective function optimizes next-token prediction while jointly calibrating the self-supervised confidence head:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM}} + \lambda_{\text{conf}} \mathcal{L}_{\text{conf}}$$

where $\lambda_{\text{conf}} = 0.10$.

### 1. Weighted Language Modeling Loss ($\mathcal{L}_{\text{LM}}$)
Token-level weighted cross-entropy applied strictly across generated text tokens (prefix positions are masked from loss computation):

$$\mathcal{L}_{\text{LM}} = \frac{\sum_{t \in \text{valid}} w_t \cdot \left( -\log P(y_t \mid x_{<t}, \text{multimodal context}) \right)}{\sum_{t \in \text{valid}} w_t}$$

- **Ground-Truth Physical Facts**: $w_t = 1.0$ on verified numerical and categorical slots (severity, peak discharge bin, inundation extent, depth class).
- **Emergency Telemetry & Directives**: $w_t = 1.5$ on emergency directives, infrastructure alerts, and sector-specific guidance, penalizing generic text degeneration.
- **Padding**: Ignored via `ignore_index = -100`.

### 2. Confidence Calibration Loss ($\mathcal{L}_{\text{conf}}$)
The auxiliary confidence head outputs $c_t \in (0, 1)$ via Sigmoid. The binary self-supervised ground truth $y^*_t$ reflects whether the model's argmax token prediction was correct:

$$y^*_t = \begin{cases} 1 & \text{if } \arg\max_{v} z_{t, v} = y_t \\ 0 & \text{if } \arg\max_{v} z_{t, v} \ne y_t \end{cases}$$

$$\mathcal{L}_{\text{conf}} = -\frac{1}{N_{\text{valid}}} \sum_{t \in \text{valid}} \left[ y^*_t \log(c_t) + (1 - y^*_t) \log(1 - c_t) \right]$$

---

## Dataset & Split Integrity

The dataset comprises 516 hydraulic simulation scenarios across 10 distinct morphological years. To eliminate data leakage, validation and test splits are strictly segregated by year:

| Split | Years Included | Sample Count | Purpose |
|---|---|---|---|
| **Training** | Years 1 to 8 | 418 samples | Model optimization and feature representation |
| **Validation** | Year 9 | 44 samples | Checkpoint selection and hyperparameter tuning |
| **Test (Held-Out)** | Year 10 | 54 samples | Final unseen generalization and scenario benchmarking |

### Text Target Formatting
Each target text consists of a 2-part structure:
1. **Factual Physical Evaluation**: Seven discrete hydraulic slots (severity, peak discharge bin, inundation area bin, dominant depth class, volume tier, rising limb dynamics, and lag time).
2. **Operational Emergency Telemetry**: Sector alert level, critical infrastructure at risk (e.g., airport runways, transit bridges), spreading probability, and emergency dispatch contact channels.

---

## Repository Structure

```
SLM/
├── data/
│   ├── manifest.csv               # Master index of 516 flood scenarios
│   ├── tokenizer.json             # BPE tokenizer state (848 tokens)
│   ├── vocab.json                 # Vocabulary mapping table
│   └── processed_dataset.pt       # Preprocessed tensor cache
├── BTP_FLOOD_DATA/                # 516 simulation folders (year1 to year10)
│   ├── new_samples_mapping.csv    # Cross-reference sample index
│   └── year*/plan*/               # plan*.csv (hydrograph) + plan*.jpeg (depth map)
├── user_notes/                    # Standardized operational emergency telemetry
│   ├── generate_notes.py          # Deterministic 5-pattern note generator
│   └── year*/plan*.txt            # Ground-truth plan notes
├── models/
│   └── checkpoints/               # Trained model checkpoints (best_model.pt)
├── logs/                          # Execution logs and evaluation reports
├── scripts/
│   ├── config.py                  # Model architecture and training configuration
│   ├── tokenizer.py               # BPE tokenization wrapper
│   ├── model.py                   # FloodSLM architecture, projectors, decoder
│   ├── dataset.py                 # PyTorch Dataset with dynamic modality dropout
│   ├── prepare_dataset.py         # Full data processing and tensor compilation
│   ├── train.py                   # Mixed-modality training loop
│   ├── evaluate.py                # Factual verification and report generator
│   └── fact_evaluator.py          # 7-slot extraction and evaluation engine
├── tests/
│   └── test_robustness.py         # Unit tests for encoders, dropout, and fallbacks
├── submit_train.sh                # SLURM submission script for HPC execution
└── README.md
```

---

## Installation & Setup

### Prerequisites
- Linux / RHEL / Windows with PowerShell
- Python 3.10+
- CUDA-compatible GPU recommended (tested on NVIDIA H100 80GB and RTX series)

### Environment Configuration
```bash
conda create -n flood_slm python=3.10 -y
conda activate flood_slm
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install tokenizers numpy pillow pandas
```

---

## Execution Workflow

### 1. Data Compilation & Tokenizer Training
Extracts flood map patch grids, resamples hydrographs, generates standardized telemetry notes, fits the 848-token BPE tokenizer, and compiles `data/processed_dataset.pt`:

```bash
python -m scripts.prepare_dataset
```

### 2. Model Training
Runs multimodal training with gradient accumulation, modality dropout, and cosine learning rate decay:

```bash
python -m scripts.train \
    --batch_size 16 \
    --gradient_accumulation_steps 2 \
    --learning_rate 3e-4 \
    --min_learning_rate 3e-5 \
    --max_iters 4000 \
    --warmup_iters 200 \
    --eval_interval 200 \
    --modality_dropout_prob 0.20 \
    --user_text_weight 1.5 \
    --checkpoint_dir "models/checkpoints" \
    --log_dir "logs"
```

### 3. Cluster Submission via SLURM
A ready-to-use SLURM batch script is included for GPU-equipped HPC clusters. It handles data extraction, manifest verification, note generation, dataset compilation, training, and evaluation in a single job:

```bash
sed -i 's/\r$//' submit_train.sh
sbatch submit_train.sh
squeue --me
```

### 4. Downstream Evaluation Across Scenarios
Evaluates the best checkpoint against the held-out Year 10 test set across all three operational scenarios (*Both Modalities*, *Image Only*, *Hydrograph Only*):

```bash
python -m scripts.evaluate \
    --checkpoint "models/checkpoints/best_model.pt" \
    --dataset_path "data/processed_dataset.pt" \
    --vocab_path "data/vocab.json" \
    --output_report "logs/evaluation_report.md" \
    --test_years 10 \
    --max_new_tokens 250
```

### 5. Robustness Testing
Executes unit tests covering modality dropout ratios, embedding consistency, forward pass integrity, and uncertainty calibration:

```bash
python -m unittest tests/test_robustness.py
```

---

## Benchmark Results (Held-Out Year 10)

Evaluation on the 54 held-out test plans of Year 10 demonstrating multimodal performance and graceful degradation under sensor loss:

### 1. Scenario Summary

| Scenario | Fact Accuracy | Hallucination Rate | Mean Confidence | Low-Confidence Rate |
|---|---|---|---|---|
| **Both Modalities** | **82.5%** | 17.2% | 0.942 | 0.0% |
| **Image Only (Discharge Missing)** | **66.4%** | 33.2% | 0.935 | 0.0% |
| **Hydrograph Only (Map Missing)** | **62.4%** | 37.6% | 0.939 | 0.0% |

### 2. Per-Slot Accuracy Breakdown

| Evaluated Physical Slot | Both Modalities | Image Only | Hydrograph Only | Key Resilient Sensor |
|---|---|---|---|---|
| **Flood Severity Class** | 98.1% | 92.6% | 100.0% | Robust across all scenarios |
| **Inundation Area Extent** | 98.1% | 100.0% | 24.1% | Resilient to Map Imagery |
| **Dominant Depth Class** | 90.7% | 90.7% | 90.7% | Resilient across all scenarios |
| **Peak Discharge Bin** | 85.2% | 77.8% | 35.2% | Multimodal Synergy |
| **Runoff Volume Tier** | 79.6% | 51.9% | 77.8% | Resilient to Hydrograph |
| **Lag Time Bin** | 70.4% | 24.1% | 64.8% | Resilient to Hydrograph |
| **Rising Limb Dynamics** | 55.6% | 27.8% | 44.4% | Resilient to Hydrograph |

### 3. Sample Generation Output (Year 10, Plan 1)

```
this is a high flood event . the hydrograph shows moderate peak discharge . 
runoff volume over the whole event was moderate . the hydrograph rises in a 
moderate manner and the lag time is extended . the dominant water depth across 
flooded zones is deep ( 1 . 0 – 2 . 0 m ) . inundation extent across the basin 
is moderate . orange alert is active across the midstream sector ; be prepared 
to evacuate to higher ground at short notice . the river is spilling primarily 
across the northern floodplain in the midstream reach . critical infrastructure 
at risk includes the chennai airport runway extension and the kathipara junction 
approaches . chance of further flood spreading is moderate ; monitor shallow 
fringes and drainage channels closely . emergency response teams are deployed ; 
contact district disaster control room at 1077 or rescue services at 101 .
```

---

## Graceful Degradation Analysis

The model exhibits structured graceful degradation under partial observations:
- **Full Modality Deployment**: Joint spatial and discharge conditioning yields the highest factual precision (82.5%) and cross-validates boundary cases.
- **Image-Only Resilience**: When gauge sensors are severed, spatial coverage remains resilient (100.0% area accuracy, 92.6% severity accuracy). Peak flow estimates rely on spatial extent proxies.
- **Hydrograph-Only Resilience**: When satellite/aerial coverage is unavailable (e.g., cloud occlusion), volume estimation (77.8%) and severity categorization (100.0%) remain resilient. Spatial spread estimates exhibit conservative default baselines.
