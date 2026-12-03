#!/bin/bash
#SBATCH --time=00:05:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --job-name=generate_lora

date '+[%H:%M:%S-%d/%m/%y]'

# Run from the repo root (submit with: sbatch jobs/generate.sh from the NLP-project3 folder)
cd "${SLURM_SUBMIT_DIR:-.}"
set -euo pipefail
export HF_HUB_OFFLINE=1   # models come from the cache filled by jobs/download_models.job
INSTRUCTION_TYPE="few-shot"
MODEL_NAME="qwen-0.5b-instruct-ft-lora"
SEED=0
# few-shot only: 28 = one random example per label, fewer = random comments; SHUFFLE=true shuffles their order
N_SHOTS=28
SHUFFLE=false
FOLDS=5
# generate.py reads ../data/*.csv relative to utils/, so it runs from inside utils/;
# predictions are written to <repo>/predictions
OUTPUT_PATH="../predictions"

echo "Activating environment"
# Shared project environment: modules, venv and HF cache (set up with jobs/install_env.sh)
source jobs/env.sh

echo "Executing python script"
#Generating the in-distribution predictions
cd utils
python3 generate.py \
  --instruction_type "${INSTRUCTION_TYPE}" \
  --model_name "${MODEL_NAME}" \
  --seed "${SEED}" \
  --folds "${FOLDS}" \
  --n_shots "${N_SHOTS}" \
  $( [ "${SHUFFLE}" = "true" ] && echo "--shuffle_examples" ) \
  --output_path "${OUTPUT_PATH}" \
  --adapter_path "lora-models"
cd ..

date '+[%H:%M:%S-%d/%m/%y]'