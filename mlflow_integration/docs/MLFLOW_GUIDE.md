# MLFlow Integration Guide for YOLOX PPE Detection

## Quick Start

### 1. Install Dependencies
```bash
pip install mlflow python-dotenv
```

### 2. View Current Configuration
```bash
python mlflow_setup.py --show-config
```

### 3. Start MLFlow Server
```bash
python mlflow_setup.py --server
```

Or manually with backend store configuration:
```bash
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:////home/ubuntu/YOLOX/mlflow.db \
  --default-artifact-root /home/ubuntu/YOLOX/mlruns \
  --allowed-hosts '*' \
  --cors-allowed-origins '*'
```

MLFlow dashboard will be available at: **http://0.0.0.0:5000** or **http://localhost:5000**

### 4. Train with MLFlow Tracking
```bash
# Load environment and train
source .env.mlflow
python tools/train.py -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8
```

---

## What Gets Tracked?

When you train with MLFlow (`-l mlflow` flag), YOLOX automatically logs:

### **Parameters**
- Learning rate, batch size, epochs
- Data augmentation settings
- Model architecture parameters
- Optimizer configuration

### **Metrics**
- Training loss, validation loss
- mAP (mean Average Precision)
- Precision, Recall, F1 Score
- GPU memory usage, training speed

### **Artifacts**
- Best model checkpoint
- Periodic model checkpoints (every 5 epochs)
- Training logs
- Config files

### **System Metrics**
- GPU utilization
- Memory usage
- CPU usage
- Training time

---

## Workflow Example

### Step 1: Start MLFlow Server (Terminal 1)
```bash
python mlflow_setup.py --server
```

### Step 2: Train Model (Terminal 2)
```bash
cd /home/ubuntu/YOLOX
python tools/train.py \
    -l mlflow \
    -f exps/ppe/yolox_s_ppe.py \
    -d 1 \
    -b 8 \
    --fp16
```

### Step 3: Monitor Training (Browser)
Open: **http://0.0.0.0:5000** or **http://localhost:5000**

- View real-time metrics
- Compare different runs
- Download best model

### Step 4: Compare Experiments
1. Go to http://127.0.0.1:5000
2. Click "Experiments" → "YOLOX_PPE_Detection"
3. Compare metrics across runs
4. Select best model for deployment

---

## Backend Store Configuration

MLFlow stores experiment data in a backend store and artifacts in an artifact root directory.

**Default Configuration:**
- **Backend Store:** SQLite database at `sqlite:////home/ubuntu/YOLOX/mlflow.db`
- **Artifact Root:** `/home/ubuntu/YOLOX/mlruns/`

**Start server with backend store:**
```bash
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:////home/ubuntu/YOLOX/mlflow.db \
  --default-artifact-root /home/ubuntu/YOLOX/mlruns
```

**For other backends** (PostgreSQL, MySQL, etc.):
```bash
# PostgreSQL example
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri postgresql://user:password@localhost/mlflow \
  --default-artifact-root /path/to/artifacts
```

## Network Access Configuration

MLFlow is configured to accept connections from all hosts (`0.0.0.0`) with CORS enabled for cross-origin requests. This allows access from:
- Local: `http://localhost:5000`
- Remote: `http://<your-server-ip>:5000`
- Any origin via CORS

**Security Note:** For production environments, restrict `MLFLOW_ALLOWED_HOSTS` and `MLFLOW_CORS_ALLOWED_ORIGINS` to specific domains instead of `*`.

Example for production:
```bash
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:////home/ubuntu/YOLOX/mlflow.db \
  --allowed-hosts "mlflow.yourcompany.com" \
  --cors-allowed-origins "https://yourcompany.com"
```

## Configuration Options

Edit `.env.mlflow` to customize:

| Variable | Default | Description |
|----------|---------|-------------|
| `MLFLOW_TRACKING_URI` | `http://0.0.0.0:5000` | MLFlow server address |
| `MLFLOW_ALLOWED_HOSTS` | `*` | Allowed hosts (use `*` for all) |
| `MLFLOW_CORS_ALLOWED_ORIGINS` | `*` | CORS allowed origins (use `*` for all) |
| `MLFLOW_EXPERIMENT_NAME` | `/YOLOX_PPE_Detection` | Experiment name |
| `YOLOX_MLFLOW_LOG_MODEL_PER_n_EPOCHS` | `5` | Save model every N epochs |
| `MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING` | `True` | Log GPU/CPU metrics |

---

## Example Training Commands

### Basic Training
```bash
python tools/train.py -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8
```

### With Mixed Precision (Faster)
```bash
python tools/train.py -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --fp16
```

### Resume Training from Checkpoint
```bash
python tools/train.py \
    -l mlflow \
    -f exps/ppe/yolox_s_ppe.py \
    -d 1 -b 8 \
    --resume \
    -c YOLOX_outputs/yolox_s_ppe/best_ckpt.pth
```

### Multiple GPUs
```bash
python -m torch.distributed.launch \
    --nproc_per_node=2 \
    tools/train.py \
    -l mlflow \
    -f exps/ppe/yolox_s_ppe.py \
    -b 16
```

---

## Viewing Results

### Dashboard Features
1. **Experiments Tab** - See all training runs
2. **Runs Tab** - Compare multiple training sessions
3. **Metrics** - View loss, mAP, precision curves
4. **Artifacts** - Download trained models
5. **Parameters** - See exact training configuration

### Loading Model for Inference
```python
import mlflow

# Load model from MLFlow
model_uri = "models:/yolox_ppe/production"
model = mlflow.pytorch.load_model(model_uri)

# Or load from run artifacts
mlflow.set_tracking_uri("http://127.0.0.1:5000")
client = mlflow.tracking.MlflowClient()
runs = client.search_runs(experiment_ids=["0"])
best_run = max(runs, key=lambda r: r.data.metrics.get("mAP", 0))

# Download artifacts
artifacts = client.download_artifacts(best_run.info.run_id, "")
```

---

## Troubleshooting

### MLFlow Server Not Starting
```bash
# Check if port 5000 is already in use
lsof -i :5000

# Use different port
mlflow server --host 127.0.0.1 --port 5001
```

### Model Not Being Logged
- Check `.env.mlflow` has `YOLOX_MLFLOW_LOG_MODEL_ARTIFACTS=True`
- Ensure training completes successfully
- Check MLFlow server is running

### Connect to Remote MLFlow Server
Edit `.env.mlflow`:
```
MLFLOW_TRACKING_URI=http://remote-server:5000
```

### View Logs from Training
```bash
# MLFlow stores runs in mlruns/ directory
ls -la mlruns/
```

---

## Next Steps

1. ✓ Install MLFlow: `pip install mlflow`
2. ✓ Configure `.env.mlflow`
3. ✓ Start server: `python mlflow_setup.py --server`
4. ✓ Run training: `python tools/train.py -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8`
5. ✓ View dashboard: http://127.0.0.1:5000
6. ✓ Deploy best model to production
