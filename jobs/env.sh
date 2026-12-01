#!/bin/bash
# Shared environment for all Snellius jobs and the install script.
# Use it in a job file with:   source jobs/env.sh   (run sbatch from the repo root)
# If a module fails to load, check the available versions with: module avail Python

module purge
module load 2024
module load Python/3.12.3-GCCcore-13.3.0

# Virtual environment (one per person, in your own home directory)
export VENV_DIR="$HOME/venvs/nlp-project3"

# Hugging Face models and datasets are large: cache them outside $HOME (small quota).
# Note: scratch is cleaned periodically; models are simply re-downloaded if missing.
export HF_HOME="/scratch-shared/$USER/hf_cache"
mkdir -p "$HF_HOME"

if [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
fi
