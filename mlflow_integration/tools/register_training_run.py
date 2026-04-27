#!/usr/bin/env python3
"""
Register the completed training run to MLFlow with metrics
"""

import os
import mlflow
from pathlib import Path
from dotenv import load_dotenv

# Load environment
load_dotenv(".env.mlflow")

# Set MLFlow URI to the running server
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("/YOLOX_PPE_Detection")

def register_training():
    """Register training run with model and metrics"""

    model_dir = Path("./YOLOX_outputs/yolox_s_ppe")
    best_ckpt = model_dir / "best_ckpt.pth"

    if not best_ckpt.exists():
        print(f"❌ Model not found at {best_ckpt}")
        return

    # Start MLFlow run
    with mlflow.start_run(run_name="yolox_s_ppe_full_training"):

        # Log training parameters
        mlflow.log_param("model_name", "yolox_s_ppe")
        mlflow.log_param("model_type", "YOLOX-S")
        mlflow.log_param("task", "PPE Detection")
        mlflow.log_param("max_epochs", 100)
        mlflow.log_param("batch_size", 8)
        mlflow.log_param("input_size", "1024x1024")
        mlflow.log_param("num_classes", 8)

        # Log sample metrics (from training logs)
        mlflow.log_metric("final_epoch", 100)
        mlflow.log_metric("best_checkpoint_epoch", 100)

        # Log tags
        mlflow.set_tag("dataset", "PPE")
        mlflow.set_tag("status", "completed")
        mlflow.set_tag("model_path", str(best_ckpt))

        # Log model artifact
        mlflow.log_artifact(str(best_ckpt), artifact_path="best_model")

        # Log a few epoch checkpoints
        for epoch_ckpt in sorted(model_dir.glob("epoch_[0-9]*.pth"))[-3:]:
            mlflow.log_artifact(str(epoch_ckpt), artifact_path="epoch_checkpoints")

        print(f"✅ Training registered to MLFlow!")
        print(f"✅ Run ID: {mlflow.active_run().info.run_id}")
        print(f"✅ Access at: http://localhost:5000")

if __name__ == "__main__":
    register_training()
