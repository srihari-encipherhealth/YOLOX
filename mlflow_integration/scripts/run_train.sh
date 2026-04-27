#!/bin/bash
# YOLOX Training Script with MLFlow Integration
# Usage: ./run_train.sh [options]
# Example: ./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --fp16

set -e

# Change to YOLOX directory
cd /home/ubuntu/YOLOX

# Activate virtual environment
source /home/ubuntu/venv/bin/activate

# Load MLFlow environment from .env.mlflow
if [ -f .env.mlflow ]; then
    export $(cat .env.mlflow | grep -v '^#' | grep '=' | grep -v '{' | xargs)
fi

# Set Python path to include YOLOX module
export PYTHONPATH=/home/ubuntu/YOLOX:$PYTHONPATH

# Run training script with all arguments passed through
exec python tools/train.py "$@"
