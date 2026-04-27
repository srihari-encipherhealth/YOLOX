#!/usr/bin/env python3
"""
Log existing trained YOLOX model to MLFlow
This registers your already-trained model in the MLFlow UI
"""

import os
import mlflow
import torch
from pathlib import Path
from dotenv import load_dotenv

# Load MLFlow config
load_dotenv(".env.mlflow")

def log_existing_model():
    """Log your existing trained model to MLFlow"""

    # Set MLFlow tracking URI
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("/YOLOX_PPE_Detection")

    # Start a new run
    with mlflow.start_run(run_name="PPE_YOLOX_S_Trained"):
        # Model path
        model_path = Path("/home/ubuntu/YOLOX/YOLOX_outputs/yolox_s_ppe")
        best_ckpt = model_path / "best_ckpt.pth"

        if not best_ckpt.exists():
            print(f"⚠️  Best checkpoint not found at {best_ckpt}")
            print(f"Available checkpoints:")
            for ckpt in sorted(model_path.glob("*.pth")):
                print(f"  - {ckpt.name}")
            return

        # Log model info
        mlflow.log_param("model_name", "yolox_s_ppe")
        mlflow.log_param("checkpoint_path", str(best_ckpt))
        mlflow.log_param("model_type", "YOLOX-S")
        mlflow.log_param("task", "PPE Detection")

        # Log model artifact
        mlflow.log_artifact(str(best_ckpt), artifact_path="model")

        # Log tags for organization
        mlflow.set_tag("dataset", "PPE")
        mlflow.set_tag("status", "pre-trained")

        print(f"✓ Model logged to MLFlow!")
        print(f"✓ Run ID: {mlflow.active_run().info.run_id}")
        print(f"✓ Access at: http://localhost:5000")

if __name__ == "__main__":
    log_existing_model()
