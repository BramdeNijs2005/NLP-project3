#!/bin/bash
#SBATCH --time=00:45:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --job-name=generate_ood

# Out-of-domain evaluation on dair-ai/emotion tweets (domain shift).
# First, once on the LOGIN node:  source jobs/env.sh && python utils/download_ood.py
# Then submit from the repo root:  sbatch jobs/generate_ood.sh
#
# Runs the model 0-shot on the same 2,000 tweets. FOLDS=3 so the LoRA model uses its
# 3 fold adapters (mean ± std).
# Predictions: predictions/ood/   Results: results/ood/ood_results.csv

date '+[%H:%M:%S-%d/%m/%y]'
cd "${SLURM_SUBMIT_DIR:-.}"
set -euo pipefail
export HF_HUB_OFFLINE=1

# Best in-domain model (0-shot, macro-F1 0.347). Add more names here to compare models.
MODELS="llama-3b-instruct-ft-lora llama-3b-instruct"
INSTRUCTION_TYPE="0-shot"
# goemotions = prompt with all 28 GoEmotions labels (same task as in-domain)
# dair       = prompt with only the 6 tweet labels (sadness, joy, love, anger, fear, surprise)
LABEL_SET="dair"
if [ "${LABEL_SET}" = "dair" ]; then OOD_TAG="dair-labels-${INSTRUCTION_TYPE}"; else OOD_TAG="${INSTRUCTION_TYPE}"; fi
FOLDS=3
SEED=0

source jobs/env.sh
cd utils
if [ ! -f ../data/ood/dair_emotion_test.csv ]; then
  echo "Missing ../data/ood/dair_emotion_test.csv: run utils/download_ood.py on the login node first"; exit 1
fi

for MODEL_NAME in ${MODELS}; do
  echo "=== ${MODEL_NAME} on dair-emotion (${INSTRUCTION_TYPE}, ${LABEL_SET} labels) ==="
  python3 generate.py \
    --data dair-emotion \
    --label_set "${LABEL_SET}" \
    --instruction_type "${INSTRUCTION_TYPE}" \
    --model_name "${MODEL_NAME}" \
    --seed "${SEED}" \
    --folds "${FOLDS}" \
    --output_path ../predictions \
    --adapter_path lora-models
done

echo "Evaluating (Ekman level, in-domain vs out-of-domain)"
python3 evaluate_ood.py --models ${MODELS} --tag "${INSTRUCTION_TYPE}" --ood_tag "${OOD_TAG}" --folds "${FOLDS}"
cd ..
date '+[%H:%M:%S-%d/%m/%y]'
