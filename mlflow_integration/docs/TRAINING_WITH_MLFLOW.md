# YOLOX Training with MLFlow Complete Guide

## Overview

This guide shows you how to train your YOLOX PPE Detection model and track all metrics with MLFlow.

**What you get:**
- 📊 Real-time training metrics (loss, mAP, precision, recall)
- 📈 Interactive graphs and visualizations
- 💾 Model checkpoints and artifacts
- 📝 Training parameters and configuration
- 🔍 Experiment comparison and analysis

---

## Quick Start (3 Steps)

### Step 1: Start MLFlow Server

```bash
cd /home/ubuntu/YOLOX
source /home/ubuntu/venv/bin/activate
python mlflow_setup.py --server
```

Or manually:
```bash
mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlruns \
  --allowed-hosts '*' --cors-allowed-origins '*'
```

**Access dashboard:** http://localhost:5000

### Step 2: Train Your Model

```bash
cd /home/ubuntu/YOLOX
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --fp16
```

Or use the original train.py:
```bash
source /home/ubuntu/venv/bin/activate
export PYTHONPATH=/home/ubuntu/YOLOX:$PYTHONPATH
python tools/train.py -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --fp16
```

### Step 3: View Results in MLFlow

1. Open browser: **http://localhost:5000**
2. Go to: **Experiments → /YOLOX_PPE_Detection**
3. Click on your training run
4. View tabs:
   - **Model metrics** - Loss curves, mAP, Precision, Recall
   - **System metrics** - GPU/CPU usage
   - **Artifacts** - Model checkpoints
   - **Parameters** - Training config

---

## Training Commands

### Basic Training (CPU)
```bash
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 0 -b 4
```

### GPU Training (Single GPU)
```bash
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --fp16
```

### GPU Training (Multiple GPUs)
```bash
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 2 -b 16 --fp16
```

### Resume Training from Checkpoint
```bash
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --resume -c YOLOX_outputs/yolox_s_ppe/best_ckpt.pth
```

### Different Model Sizes
```bash
# Small model (faster, less accurate)
./run_train.sh -l mlflow -f exps/default/yolox_s.py -d 1 -b 8

# Medium model (balanced)
./run_train.sh -l mlflow -f exps/default/yolox_m.py -d 1 -b 8

# Large model (slower, more accurate)
./run_train.sh -l mlflow -f exps/default/yolox_l.py -d 1 -b 8
```

---

## Viewing Results in MLFlow UI

### 1. Model Metrics Tab
Shows all training metrics over time:

| Metric | Description | Good Value |
|--------|-------------|-----------|
| `train_loss` | Training loss (lower is better) | < 0.3 |
| `val_loss` | Validation loss (lower is better) | < 0.4 |
| `mAP` | Mean Average Precision (higher is better) | > 0.85 |
| `precision` | True positives / All positives | > 0.90 |
| `recall` | True positives / All actual positives | > 0.85 |
| `f1_score` | Harmonic mean of precision & recall | > 0.87 |

### 2. System Metrics Tab
Monitor resource usage:
- GPU memory usage
- GPU utilization
- CPU usage
- Training speed (samples/sec)

### 3. Parameters Tab
Review your training configuration:
- Model architecture (depth, width)
- Learning rate schedule
- Batch size
- Data augmentation settings
- Number of epochs

### 4. Artifacts Tab
Download your trained models:
- `best_ckpt.pth` - Best performing model
- `epoch_*.pth` - Checkpoint at each epoch

---

## Understanding the Metrics

### Loss Curves
- **Training Loss** - Should decrease smoothly
- **Validation Loss** - Should follow training loss, not too far behind

```
Loss
 |
 |     Training loss
 | ╱╲╱╲╱
 |╱    ╲
 |      ╲
 |       ╲
 |        ──── Validation loss
 └─────────────────── Epochs
```

### mAP (Mean Average Precision)
- Measures how well model detects objects
- Range: 0 to 1 (1 = perfect)
- **> 0.85** is good for production
- **> 0.90** is excellent

### Precision vs Recall
- **Precision** - How many detections are correct
- **Recall** - How many objects are found
- **F1 Score** - Balance between precision and recall

---

## Comparing Multiple Training Runs

### In MLFlow UI:

1. Go to **Experiments → /YOLOX_PPE_Detection**
2. Select multiple runs (click checkboxes)
3. Click **"Compare"** button
4. View side-by-side:
   - Final metrics
   - Parameters
   - Charts

### Best Practices:
- Train with different:
  - Learning rates
  - Batch sizes
  - Model sizes (s/m/l)
  - Data augmentation settings
- Compare results
- Pick best performing model

---

## File Organization

### MLFlow Setup Files
```
/home/ubuntu/YOLOX/
├── .env.mlflow              # MLFlow configuration
├── mlflow_setup.py          # Setup script
├── run_train.sh             # Wrapper for train.py
├── mlflow.db                # Database (auto-created)
└── mlruns/                  # Artifact storage
```

### Training Utilities
```
/home/ubuntu/YOLOX/
├── log_existing_model.py    # Log pre-trained models
├── register_training_run.py # Register completed runs
└── extract_and_log_metrics.py # Extract and log metrics
```

### Documentation
```
/home/ubuntu/YOLOX/
├── README.md                # Main documentation
├── MLFLOW_GUIDE.md          # MLFlow detailed guide
└── TRAINING_WITH_MLFLOW.md  # This file
```

---

## Troubleshooting

### MLFlow Server Won't Start

**Error:** Port 5000 already in use
```bash
# Find process on port 5000
lsof -i :5000

# Kill it
kill -9 <PID>

# Restart server
python mlflow_setup.py --server
```

### Can't See Training Metrics

**Problem:** Metrics not appearing in UI

**Solution:**
1. Make sure MLFlow server is running: `http://localhost:5000`
2. Check training script uses `-l mlflow` flag
3. Verify database: `ls -la mlflow.db`
4. Check experiment ID: `python mlflow_setup.py --show-config`

### Model Not Showing in Registry

**Problem:** Model artifacts not appearing

**Solution:**
```bash
# Register manually
python register_training_run.py

# Or extract metrics
python extract_and_log_metrics.py
```

### GPU Not Being Used

**Problem:** Training runs on CPU even with `-d 1`

**Solution:**
```bash
# Check if CUDA available
python -c "import torch; print(torch.cuda.is_available())"

# Use CPU training
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 0 -b 4
```

---

## Advanced Usage

### Custom Training Script with MLFlow

```python
import mlflow
import torch

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("/YOLOX_PPE_Detection")

with mlflow.start_run():
    # Log parameters
    mlflow.log_param("learning_rate", 0.001)
    
    # Train model
    for epoch in range(100):
        loss = train_epoch()
        
        # Log metrics at each step
        mlflow.log_metric("loss", loss, step=epoch)
    
    # Log final model
    torch.save(model.state_dict(), "model.pth")
    mlflow.log_artifact("model.pth")
```

### Export Model for Deployment

```bash
# Get best model from MLFlow
cd /home/ubuntu/YOLOX

# Copy to deployment directory
cp YOLOX_outputs/yolox_s_ppe/best_ckpt.pth deployment/model.pth

# Convert to ONNX (for faster inference)
python tools/export_onnx.py -n yolox_s -c YOLOX_outputs/yolox_s_ppe/best_ckpt.pth
```

---

## Next Steps

1. ✅ Start MLFlow server: `python mlflow_setup.py --server`
2. ✅ Run training: `./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8`
3. ✅ View metrics: http://localhost:5000
4. ✅ Compare runs and pick best model
5. ✅ Deploy to production

---

## Support

For issues:
- Check `.env.mlflow` configuration
- Review `MLFLOW_GUIDE.md` for detailed setup
- Check MLFlow server logs: `ps aux | grep mlflow`
- Verify database: `ls -la mlflow.db mlruns/`

---

**Happy Training! 🚀**
