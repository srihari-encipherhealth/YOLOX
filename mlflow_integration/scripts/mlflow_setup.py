#!/usr/bin/env python3
"""
MLFlow Setup and Configuration for YOLOX PPE Detection
Initialize MLFlow environment and create tracking configuration
"""

import os
import json
import argparse
from pathlib import Path
from dotenv import load_dotenv

def load_mlflow_config():
    """Load MLFlow configuration from .env.mlflow"""
    env_file = Path(__file__).parent / ".env.mlflow"

    if env_file.exists():
        load_dotenv(env_file)
        print(f"✓ Loaded MLFlow config from {env_file}")
    else:
        print(f"✗ MLFlow config file not found: {env_file}")
        return False

    return True

def start_mlflow_server(host="0.0.0.0", port=5000):
    """Start MLFlow tracking server"""
    import subprocess
    import secrets

    # Load .env.mlflow if it exists
    load_mlflow_config()

    # Get or generate secret key
    secret_key = os.getenv("MLFLOW_FLASK_SERVER_SECRET_KEY")
    if not secret_key:
        secret_key = secrets.token_hex(32)
    os.environ["MLFLOW_FLASK_SERVER_SECRET_KEY"] = secret_key

    # Use SQLite database in current directory
    db_path = "sqlite:///mlflow.db"  # Relative path - MLFlow will create in current directory
    artifacts_path = "./mlruns"
    cmd = f"mlflow server --host {host} --port {port} --backend-store-uri {db_path} --default-artifact-root {artifacts_path} --allowed-hosts '*' --cors-allowed-origins '*'"
    print(f"Starting MLFlow server: {cmd}")
    print(f"Access dashboard at: http://{host}:{port}")
    print(f"Server is accessible from: http://localhost:{port}")

    try:
        subprocess.run(cmd, shell=True)
    except KeyboardInterrupt:
        print("\n✓ MLFlow server stopped")

def show_training_command():
    """Show example training command with MLFlow"""
    print("\n" + "="*70)
    print("YOLOX Training with MLFlow Integration")
    print("="*70)

    commands = [
        ("Basic Training (single GPU)",
         "python tools/train.py -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8"),

        ("With FP16 (mixed precision)",
         "python tools/train.py -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --fp16"),

        ("Multiple GPUs",
         "python -m torch.distributed.launch --nproc_per_node=2 tools/train.py -l mlflow -f exps/ppe/yolox_s_ppe.py -b 16"),

        ("Resume Training",
         "python tools/train.py -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --resume -c checkpoint.pth"),
    ]

    for i, (desc, cmd) in enumerate(commands, 1):
        print(f"\n{i}. {desc}")
        print(f"   {cmd}")

    print("\n" + "="*70)
    print("MLFlow Dashboard: http://127.0.0.1:5000")
    print("="*70)

def show_config():
    """Display current MLFlow configuration"""
    load_mlflow_config()

    print("\nCurrent MLFlow Configuration:")
    print("-" * 70)

    config_keys = [
        "MLFLOW_TRACKING_URI",
        "MLFLOW_EXPERIMENT_NAME",
        "MLFLOW_TAGS",
        "YOLOX_MLFLOW_LOG_MODEL_ARTIFACTS",
        "YOLOX_MLFLOW_LOG_MODEL_PER_n_EPOCHS",
        "MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING",
    ]

    for key in config_keys:
        value = os.getenv(key, "NOT SET")
        print(f"{key:<40} = {value}")

    print("-" * 70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MLFlow setup for YOLOX")
    parser.add_argument("--server", action="store_true", help="Start MLFlow server")
    parser.add_argument("--host", default="127.0.0.1", help="MLFlow server host")
    parser.add_argument("--port", type=int, default=5000, help="MLFlow server port")
    parser.add_argument("--show-config", action="store_true", help="Show current configuration")
    parser.add_argument("--show-commands", action="store_true", help="Show training commands")

    args = parser.parse_args()

    if args.show_config:
        show_config()
    elif args.show_commands:
        show_training_command()
    elif args.server:
        load_mlflow_config()
        start_mlflow_server(args.host, args.port)
    else:
        load_mlflow_config()
        show_training_command()
        print("\nTo start MLFlow server: python mlflow_setup.py --server")
