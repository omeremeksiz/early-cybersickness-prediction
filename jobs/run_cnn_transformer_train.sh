#!/bin/bash
#SBATCH --account=<your_account>
#SBATCH --job-name=cnn_transformer
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=<your_partition>
#SBATCH --gres=gpu:ampere_a40:1
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH -c 4
#SBATCH --chdir=/path/to/early-cybersickness-prediction
#SBATCH --output=outputs/logs/cnn_transformer_%j/slurm-%j.out
#SBATCH --error=outputs/logs/cnn_transformer_%j/slurm-%j.out

set -eo pipefail

source ~/.bashrc
conda activate early-cybersickness-prediction
export PYTHONPATH=$(pwd):$PYTHONPATH

CONFIG=${CONFIG:-configs/cnn_transformer.yaml}
export JOB_ROOT="outputs/logs/cnn_transformer_${SLURM_JOB_ID}"
mkdir -p "${JOB_ROOT}"

CONFIG_PATH="${JOB_ROOT}/config.yaml"
cp "${CONFIG}" "${CONFIG_PATH}"
export CONFIG_PATH

export WANDB_MODE=${WANDB_MODE:-online}
export WANDB_DIR="${JOB_ROOT}"
# Set your WandB API key: export WANDB_API_KEY=<your_key>

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

find . -name "*.pyc" -delete 2>/dev/null || true
find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

python -u scripts/train_cnn_transformer.py 2>&1 | tee "${JOB_ROOT}/train.log"
