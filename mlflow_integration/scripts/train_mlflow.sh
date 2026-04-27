#!/bin/bash
# Train YOLOX with MLFlow tracking

cd /home/ubuntu/YOLOX
source /home/ubuntu/venv/bin/activate

# Load MLFlow environment variables from .env.mlflow
if [ -f .env.mlflow ]; then
    export $(cat .env.mlflow | grep -v '^#' | xargs)
fi

# Set Python path to include YOLOX module
export PYTHONPATH=/home/ubuntu/YOLOX:$PYTHONPATH

# Run training with MLFlow
python tools/train.py -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --fp16 "$@"
