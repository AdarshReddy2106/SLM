#!/bin/bash
# ==============================================================================
# SLURM Job Submission Script for Multimodal Flood SLM Training
# Cluster: IIT Palakkad Madhava HPC Cluster (RHEL 9.4, SLURM)
# Target:  GPU partition (2 GPUs per node, max walltime 12:00:00)
#
# BEFORE SUBMITTING (run once on the login node, inside the project folder):
#   1. mkdir -p logs                  # SLURM writes the .out/.err files here; it
#                                     # must exist BEFORE the job starts
#   2. Install the BPE tokenizer library into the env (compute nodes may have
#      no internet):
#        module load anaconda3-2024
#        source /home/apps/compilers/anaconda3/2024/bin/activate
#        conda activate flood_slm
#        pip install tokenizers
#   3. Make sure these were uploaded with the code:
#        scripts/, user_notes/generate_notes.py
#        BTP_FLOOD_DATA/  (516 plans: plan1-10 + extra plan11+ per year,
#                          plus new_samples_mapping.csv)
#        data/manifest.csv (optional - rebuilt automatically if stale)
#   4. If this file was edited on Windows, fix line endings:  sed -i 's/\r$//' submit_train.sh
#
# Submit:   sbatch submit_train.sh
# Monitor:  squeue --me        Cancel:  scancel <jobid>
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. SLURM Directives (Madhava Cluster Specifications)
# ------------------------------------------------------------------------------
#SBATCH --job-name=flood_slm_train             # Job name
#SBATCH --partition=gpu                        # GPU partition (max time 12:00:00)
#SBATCH --nodes=1                              # Single compute node
#SBATCH --ntasks=1                             # Single process training
#SBATCH --cpus-per-task=8                      # CPU cores for preprocessing / data loading
#SBATCH --gres=gpu:1                           # 1 GPU (required tag for the gpu partition)
#SBATCH --mem=32G                              # Memory
#SBATCH --time=04:00:00                        # 516 samples: manifest rebuild + 4000 iters + larger val/test eval; margin included
#SBATCH --output=logs/%x_%j.out                # logs/flood_slm_train_<jobid>.out
#SBATCH --error=logs/%x_%j.err                 # logs/flood_slm_train_<jobid>.err

# ------------------------------------------------------------------------------
# 2. Directory & Path Setup
# ------------------------------------------------------------------------------
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs models/checkpoints data

export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8                  # notes/descriptions contain non-ASCII (-, >=)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "========================================================================"
echo " Starting Job: $SLURM_JOB_NAME (Job ID: $SLURM_JOB_ID)"
echo " Running on Host: $(hostname)"
echo " Start Time: $(date)"
echo " Working Dir: $(pwd)"
echo "========================================================================"

# ------------------------------------------------------------------------------
# 3. Environment (Conda, as per Madhava manual)
# ------------------------------------------------------------------------------
module purge
module load anaconda3-2024 2>/dev/null || true
source /home/apps/compilers/anaconda3/2024/bin/activate 2>/dev/null || true

source "$HOME/.conda/envs/flood_slm/bin/activate" 2>/dev/null || conda activate flood_slm
export PATH="$HOME/.conda/envs/flood_slm/bin:$PATH"

echo "Python binary: $(which python)"
python -c "import torch; print(f'PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

echo "------------------------------------------------------------------------"
echo " GPU Status (nvidia-smi):"
nvidia-smi
echo "------------------------------------------------------------------------"

# ------------------------------------------------------------------------------
# 4. Pre-flight Checks
# ------------------------------------------------------------------------------
# 4a. Required Python packages (tokenizers = from-scratch BPE vocabulary)
python -c "import tokenizers, numpy, PIL; print(f'tokenizers {tokenizers.__version__} OK')"
if [ $? -ne 0 ]; then
    echo "Error: missing Python package. On the login node run:"
    echo "       conda activate flood_slm && pip install tokenizers numpy pillow"
    exit 1
fi

# 4a-2. Verify flood maps directory
N_PLANS=$(ls -d BTP_FLOOD_DATA/year*/plan*/ 2>/dev/null | wc -l)
echo "Found $N_PLANS plan folders in BTP_FLOOD_DATA"
if [ "$N_PLANS" -lt 500 ]; then
    echo "Error: Expected at least 500 plans in BTP_FLOOD_DATA, but found $N_PLANS"
    exit 1
fi

# 4b. Manifest — (re)build if missing OR if it does not cover every
#     BTP_FLOOD_DATA/yearX/planY folder (e.g. a stale 100-sample manifest
#     left over from before the extra plan11+ samples were added).
if [ -f "manifest.csv" ]; then
    cp manifest.csv data/manifest.csv
fi
N_PLANS=$(ls -d BTP_FLOOD_DATA/year*/plan*/ 2>/dev/null | wc -l)
N_ROWS=0
[ -f "data/manifest.csv" ] && N_ROWS=$(( $(wc -l < data/manifest.csv) - 1 ))
echo "Plan folders in BTP_FLOOD_DATA: $N_PLANS | samples in data/manifest.csv: $N_ROWS"
if [ "$N_ROWS" -ne "$N_PLANS" ]; then
    echo "Manifest missing or out of date. Building manifest from BTP_FLOOD_DATA..."
    python -m scripts.build_manifest || { echo "Error: manifest build failed!"; exit 1; }
fi

# 4c. Generate fresh 5-pattern user notes and synthetic tokenizer corpus
echo "Generating consistent 5-pattern user_notes/yearX/planY.txt ..."
python user_notes/generate_notes.py --overwrite || { echo "Error: note generation failed!"; exit 1; }
echo "User notes present: $(ls user_notes/year*/plan*.txt 2>/dev/null | wc -l) files"

# 4d. Build dataset: 64 description variants/sample + train BPE tokenizer
#     (data/tokenizer.json + data/vocab.json) + processed_dataset.pt
echo "Building processed dataset, description variants and BPE vocabulary..."
python -m scripts.prepare_dataset
if [ $? -ne 0 ]; then
    echo "Error: Dataset preprocessing failed!"
    exit 1
fi

# Old checkpoints were trained with the previous 82-word vocabulary and cannot
# be loaded with the new BPE vocabulary - move them aside instead of deleting.
if ls models/checkpoints/*.pt >/dev/null 2>&1; then
    OLD_DIR="models/checkpoints/old_before_${SLURM_JOB_ID}"
    mkdir -p "$OLD_DIR"
    mv models/checkpoints/*.pt "$OLD_DIR"/
    echo "Moved previous checkpoints to $OLD_DIR"
fi

# ------------------------------------------------------------------------------
# 5. Training
# ------------------------------------------------------------------------------
echo "========================================================================"
echo " Launching Multimodal Flood SLM Training..."
echo "========================================================================"

# Hyperparameters:
# - batch_size 16 x grad_accum 2 = effective batch 32
# - modality_dropout_prob 0.20 (20% image dropped, 20% hydro dropped, 60% both)
# - note_prob 0.50: half the samples include their user note as context
# - max_iters 4000: targets now vary (64 phrasings/sample), so the model needs
#   more steps than the old single-template run (which hit loss 0.0000)
python -m scripts.train \
    --batch_size 16 \
    --gradient_accumulation_steps 2 \
    --learning_rate 3e-4 \
    --min_learning_rate 3e-5 \
    --max_iters 4000 \
    --warmup_iters 200 \
    --lr_decay_iters 4000 \
    --eval_interval 200 \
    --log_interval 20 \
    --modality_dropout_prob 0.20 \
    --user_text_weight 1.5 \
    --seed 42 \
    --checkpoint_dir "models/checkpoints" \
    --log_dir "logs"

TRAIN_EXIT_CODE=$?
if [ $TRAIN_EXIT_CODE -ne 0 ]; then
    echo "Training terminated with error code $TRAIN_EXIT_CODE"
    exit $TRAIN_EXIT_CODE
fi

# ------------------------------------------------------------------------------
# 6. Evaluation on held-out Year 10 across 3 scenarios (both, image_only, hydro_only)
# ------------------------------------------------------------------------------
echo "========================================================================"
echo " Training Complete! Evaluating Best Model on Test Set..."
echo "========================================================================"

python -m scripts.evaluate \
    --checkpoint "models/checkpoints/best_model.pt" \
    --dataset_path "data/processed_dataset.pt" \
    --vocab_path "data/vocab.json" \
    --output_report "logs/evaluation_report_${SLURM_JOB_ID}.md" \
    --test_years 10 \
    --max_new_tokens 250

EVAL_EXIT_CODE=$?
if [ $EVAL_EXIT_CODE -ne 0 ]; then
    echo "Evaluation terminated with error code $EVAL_EXIT_CODE"
    exit $EVAL_EXIT_CODE
fi

echo "========================================================================"
echo " Job Completed Successfully!"
echo " End Time: $(date)"
echo " Evaluation report saved to: logs/evaluation_report_${SLURM_JOB_ID}.md"
echo "========================================================================"
