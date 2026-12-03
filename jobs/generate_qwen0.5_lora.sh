#!/bin/bash
#SBATCH --time=03:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --job-name=generate

date '+[%H:%M:%S-%d/%m/%y]'

# Run from the repo root (submit with: sbatch jobs/generate.sh from the NLP-project3 folder)
cd "${SLURM_SUBMIT_DIR:-.}"
set -euo pipefail
export HF_HUB_OFFLINE=1   # models come from the cache filled by jobs/download_models.job

MODEL_NAME="qwen-0.5b-instruct-ft-lora"

INSTRUCTION_TYPE="few-shot"
SEED=0
# few-shot only: 28 = one random example per label, fewer = random comments; SHUFFLE=true shuffles their order
N_SHOTS=28
SHUFFLE=false
FOLDS=3
# generate.py reads ../data/*.csv relative to utils/, so it runs from inside utils/;
# predictions are written to <repo>/predictions
OUTPUT_PATH="../predictions"
RESULTS_PATH="../results"

# Same name tag generate.py uses for the prediction files
if [ "${INSTRUCTION_TYPE}" = "few-shot" ]; then
  if [ "${SHUFFLE}" = "true" ]; then ORDER="shuffled"; else ORDER="ordered"; fi
  TAG="few-shot-${N_SHOTS}-${ORDER}"
else
  TAG="${INSTRUCTION_TYPE}"
fi
echo "Run: ${MODEL_NAME} ${TAG}"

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

echo "Evaluating predictions"
python3 evaluate.py \
  --model_name "${MODEL_NAME}" \
  --tag "${TAG}" \
  --predictions_path "${OUTPUT_PATH}" \
  --results_path "${RESULTS_PATH}"
cd ..


# part 2

INSTRUCTION_TYPE="few-shot"
SEED=0
# few-shot only: 28 = one random example per label, fewer = random comments; SHUFFLE=true shuffles their order
N_SHOTS=28
SHUFFLE=true
FOLDS=3
# generate.py reads ../data/*.csv relative to utils/, so it runs from inside utils/;
# predictions are written to <repo>/predictions
OUTPUT_PATH="../predictions"
RESULTS_PATH="../results"

# Same name tag generate.py uses for the prediction files
if [ "${INSTRUCTION_TYPE}" = "few-shot" ]; then
  if [ "${SHUFFLE}" = "true" ]; then ORDER="shuffled"; else ORDER="ordered"; fi
  TAG="few-shot-${N_SHOTS}-${ORDER}"
else
  TAG="${INSTRUCTION_TYPE}"
fi
echo "Run: ${MODEL_NAME} ${TAG}"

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

echo "Evaluating predictions"
python3 evaluate.py \
  --model_name "${MODEL_NAME}" \
  --tag "${TAG}" \
  --predictions_path "${OUTPUT_PATH}" \
  --results_path "${RESULTS_PATH}"
cd ..

# part 3

INSTRUCTION_TYPE="0-shot"
SEED=0
# few-shot only: 28 = one random example per label, fewer = random comments; SHUFFLE=true shuffles their order
N_SHOTS=28
SHUFFLE=false
FOLDS=3
# generate.py reads ../data/*.csv relative to utils/, so it runs from inside utils/;
# predictions are written to <repo>/predictions
OUTPUT_PATH="../predictions"
RESULTS_PATH="../results"

# Same name tag generate.py uses for the prediction files
if [ "${INSTRUCTION_TYPE}" = "few-shot" ]; then
  if [ "${SHUFFLE}" = "true" ]; then ORDER="shuffled"; else ORDER="ordered"; fi
  TAG="few-shot-${N_SHOTS}-${ORDER}"
else
  TAG="${INSTRUCTION_TYPE}"
fi
echo "Run: ${MODEL_NAME} ${TAG}"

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

echo "Evaluating predictions"
python3 evaluate.py \
  --model_name "${MODEL_NAME}" \
  --tag "${TAG}" \
  --predictions_path "${OUTPUT_PATH}" \
  --results_path "${RESULTS_PATH}"
cd ..



date '+[%H:%M:%S-%d/%m/%y]'