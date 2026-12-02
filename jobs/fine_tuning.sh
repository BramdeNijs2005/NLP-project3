#!/bin/bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --job-name=fine_tuning
#SBATCH --output=logs/%x-%j.out

date '+[%H:%M:%S-%d/%m/%y]'

cd "${SLURM_SUBMIT_DIR:-.}"
FOLD=0
MODEL_NAME="qwen-0.5b-instruct"
# In-distribution data: validation split for prompt tuning; switch to data/test_dataset.csv for final runs
INPUT_ID_PATH="data/val_dataset.csv"
OUTPUT_ID_PATH="lora-models"

echo "Activating environment"
# Shared project environment: modules, venv and HF cache (set up with jobs/install_env.sh)
source jobs/env.sh

echo "Starting fine-tuning"
cd utils
python3 fine_tuning.py \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_ID_PATH}" \
  --output_dir "${OUTPUT_ID_PATH}" \
  --use_bf16 \
  --per_device_train_batch_size 16 \
  --per_device_eval_batch_size 16

date '+[%H:%M:%S-%d/%m/%y]'