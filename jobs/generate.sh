#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out

date '+[%H:%M:%S-%d/%m/%y]'

# Run from the repo root (submit with: sbatch jobs/generate.sh from the NLP-project3 folder)
cd "${SLURM_SUBMIT_DIR:-.}"
INSTRUCTION_TYPE="0-shot"
MODEL_NAME="qwen-0.5b-instruct"
# In-distribution data: validation split for prompt tuning; switch to data/test_dataset.csv for final runs
INPUT_ID_PATH="data/val_dataset.csv"
OUTPUT_ID_PATH="predictions"

echo "Activating environment"
# Shared project environment: modules, venv and HF cache (set up with jobs/install_env.sh)
source jobs/env.sh

echo "Executing python script"
#Generating the in-distribution predictions
python3 part3/utils/generate.py \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --input_path "${INPUT_ID_PATH}" \
  --output_path "${OUTPUT_ID_PATH}"

date '+[%H:%M:%S-%d/%m/%y]'