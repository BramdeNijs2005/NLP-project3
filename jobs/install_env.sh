#!/bin/bash
# One-time environment setup on Snellius. Run on the LOGIN node from the repo root:
#   bash jobs/install_env.sh
# Re-run it after someone adds a package to requirements.txt.
set -euo pipefail

source jobs/env.sh
mkdir -p logs   # SLURM does not create the --output directory itself

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment in $VENV_DIR"
    python -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

pip install --upgrade pip
pip install -r requirements.txt

# NLTK sentence tokenizer used for paraphrasing
python -m nltk.downloader -q punkt punkt_tab

echo "Done. Check the GPU setup with: sbatch jobs/check_env.job"
