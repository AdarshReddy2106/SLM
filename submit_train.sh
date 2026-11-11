#!/bin/bash
# ==============================================================================
# SLURM Job Submission Script for Multimodal Flood SLM Training
# Cluster: IIT Palakkad Madhava HPC Cluster
# Target: GPU Partition (NVIDIA H100 80GB, 256GB RAM)
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. SLURM Directives (Madhava Cluster Specifications)
# ------------------------------------------------------------------------------
#SBATCH --job-name=flood_slm_train             # Job name
#SBATCH --partition=gpu                        # GPU partition on Madhava (Max time: 12:00:00)
#SBATCH --nodes=1                              # Run on a single compute node
#SBATCH --ntasks=1                             # 1 task (single process training)
#SBATCH --cpus-per-task=8                      # 8 CPU cores for PyTorch DataLoader workers
#SBATCH --gres=gpu:1                           # Request 1 NVIDIA H100 GPU (2 GPUs per node)
#SBATCH --mem=32G                              # Memory allocation (Node has 256GB RAM)
#SBATCH --time=04:00:00                        # Walltime (HH:MM:SS) - Partition max limit is 12:00:00
#SBATCH --output=logs/%x_%j.out                # Standard output log (logs/flood_slm_train_<jobid>.out)
#SBATCH --error=logs/%x_%j.err                 # Standard error log (logs/flood_slm_train_<jobid>.err)

# ------------------------------------------------------------------------------
# 2. Directory & Path Setup
# ------------------------------------------------------------------------------
# Move to the directory from where the job was submitted
cd "$SLURM_SUBMIT_DIR"

# Ensure log, data, and checkpoint directories exist
mkdir -p logs models/checkpoints data

# Set unbuffered I/O so logs stream in real-time to the .out file
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# ------------------------------------------------------------------------------
# 3. Environment & Conda Activation (From Madhava AIML Cluster Script)
# ------------------------------------------------------------------------------
echo "========================================================================"
echo " Starting Job: $SLURM_JOB_NAME (Job ID: $SLURM_JOB_ID)"
echo " Running on Host: $(hostname)"
echo " Start Time: $(date)"
echo " Working Dir: $(pwd)"
echo "========================================================================"

# Purge and load Anaconda module as per Madhava manual
module purge
module load anaconda3-2024 2>/dev/null || true
source /home/apps/compilers/anaconda3/2024/bin/activate 2>/dev/null || true

# Activate the unpacked conda-pack environment
source "$HOME/.conda/envs/flood_slm/bin/activate" 2>/dev/null || conda activate flood_slm

# Fail-safe: ensure Python from flood_slm is first in PATH
export PATH="$HOME/.conda/envs/flood_slm/bin:$PATH"

# Verify Python and GPU availability
echo "Python binary: $(which python)"
python -c "import torch; print(f'PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

echo "------------------------------------------------------------------------"
echo " GPU Status (nvidia-smi):"
nvidia-smi
echo "------------------------------------------------------------------------"

# ------------------------------------------------------------------------------
# 4. Pre-flight Check: Processed Dataset Verification
# ------------------------------------------------------------------------------
# Ensure data/manifest.csv is present
if [ ! -f "data/manifest.csv" ] && [ -f "manifest.csv" ]; then
    mkdir -p data
    cp manifest.csv data/manifest.csv
fi

# Build manifest if missing
if [ ! -f "data/manifest.csv" ]; then
    echo "Manifest not found. Building manifest from BTP_FLOOD_DATA..."
    python -m scripts.build_manifest
fi

echo "Building / refreshing processed dataset with latest domain descriptions and vocab..."
python -m scripts.prepare_dataset
if [ $? -ne 0 ]; then
    echo "Error: Dataset preprocessing failed!"
    exit 1
fi

# ------------------------------------------------------------------------------
# 5. Training Execution
# ------------------------------------------------------------------------------
echo "========================================================================"
echo " Launching Multimodal Flood SLM Training..."
echo "========================================================================"

# Hyperparameters:
# - batch_size 16 with grad_accum 2 = effective batch size 32
# - modality_dropout_prob 0.20 (20% image dropped, 20% hydro dropped, 60% both)
# - max_iters: 2000 (Adjust as desired; H100 trains very quickly)
# - eval_interval: 100
python -m scripts.train \
    --batch_size 16 \
    --gradient_accumulation_steps 2 \
    --learning_rate 3e-4 \
    --min_learning_rate 3e-5 \
    --max_iters 2000 \
    --warmup_iters 100 \
    --lr_decay_iters 2000 \
    --eval_interval 100 \
    --log_interval 20 \
    --modality_dropout_prob 0.20 \
    --seed 42 \
    --checkpoint_dir "models/checkpoints" \
    --log_dir "logs"

TRAIN_EXIT_CODE=$?
if [ $TRAIN_EXIT_CODE -ne 0 ]; then
    echo "Training terminated with error code $TRAIN_EXIT_CODE"
    exit $TRAIN_EXIT_CODE
fi

echo "========================================================================"
echo " Training Complete! Evaluating Best Model on Test Set Across Scenarios..."
echo "========================================================================"

# ------------------------------------------------------------------------------
# 6. Post-Training Evaluation across All 3 Modality Configurations
# ------------------------------------------------------------------------------
python -m scripts.evaluate \
    --checkpoint "models/checkpoints/best_model.pt" \
    --dataset_path "data/processed_dataset.pt" \
    --vocab_path "data/vocab.json" \
    --output_report "logs/evaluation_report_${SLURM_JOB_ID}.md" \
    --test_years 10 \
    --max_new_tokens 140

echo "========================================================================"
echo " Job Completed Successfully!"
echo " End Time: $(date)"
echo " Evaluation report saved to: logs/evaluation_report_${SLURM_JOB_ID}.md"
echo "========================================================================"
