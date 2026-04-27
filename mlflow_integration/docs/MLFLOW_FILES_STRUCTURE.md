# MLFlow Files Structure & Organization

## Complete File Organization

### 1. Configuration Files

#### `.env.mlflow` - Environment Configuration
**Location:** `/home/ubuntu/YOLOX/.env.mlflow`

**Purpose:** Contains all MLFlow settings and secrets

**Contents:**
```bash
# MLFlow Tracking Server
MLFLOW_TRACKING_URI=http://0.0.0.0:5000

# Security Configuration
MLFLOW_FLASK_SERVER_SECRET_KEY=yolox-secret-key-12345

# CORS and Network Configuration
MLFLOW_ALLOWED_HOSTS=*
MLFLOW_CORS_ALLOWED_ORIGINS=*

# Experiment Configuration
MLFLOW_EXPERIMENT_NAME=/YOLOX_PPE_Detection

# YOLOX MLFlow Logging Options
YOLOX_MLFLOW_LOG_MODEL_ARTIFACTS=True
YOLOX_MLFLOW_LOG_MODEL_PER_n_EPOCHS=5
MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING=True
```

---

### 2. Setup & Server Files

#### `mlflow_setup.py` - MLFlow Server Setup Script
**Location:** `/home/ubuntu/YOLOX/mlflow_setup.py`

**Purpose:** Start MLFlow server and configure environment

**Usage:**
```bash
# Start server
python mlflow_setup.py --server

# Show configuration
python mlflow_setup.py --show-config

# Show training commands
python mlflow_setup.py --show-commands
```

**Features:**
- Loads `.env.mlflow` configuration
- Generates secret key if needed
- Starts MLFlow on `0.0.0.0:5000`
- Shows helpful commands

---

### 3. Training Scripts

#### `run_train.sh` - Training Wrapper Script
**Location:** `/home/ubuntu/YOLOX/run_train.sh`

**Purpose:** Easy training with MLFlow integration

**Usage:**
```bash
chmod +x run_train.sh
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --fp16
```

**What it does:**
1. Activates virtual environment
2. Loads `.env.mlflow` configuration
3. Sets PYTHONPATH
4. Runs training with MLFlow tracking

#### `train_mlflow.sh` - Alternative Training Script
**Location:** `/home/ubuntu/YOLOX/train_mlflow.sh`

**Purpose:** Alternative wrapper with same functionality

**Usage:**
```bash
chmod +x train_mlflow.sh
./train_mlflow.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8
```

---

### 4. Model Logging & Registration

#### `log_existing_model.py` - Log Pre-trained Models
**Location:** `/home/ubuntu/YOLOX/log_existing_model.py`

**Purpose:** Register already-trained models to MLFlow

**Usage:**
```bash
python log_existing_model.py
```

**What it does:**
- Finds `best_ckpt.pth` from previous training
- Logs model metadata
- Creates MLFlow run with model artifact
- Shows run ID and access URL

#### `register_training_run.py` - Register Completed Training
**Location:** `/home/ubuntu/YOLOX/register_training_run.py`

**Purpose:** Register training run with model and parameters

**Usage:**
```bash
python register_training_run.py
```

**Logs:**
- Model checkpoint
- Training parameters
- Metadata tags
- Model artifacts

#### `extract_and_log_metrics.py` - Extract & Log Metrics
**Location:** `/home/ubuntu/YOLOX/extract_and_log_metrics.py`

**Purpose:** Extract metrics from training and log to MLFlow

**Usage:**
```bash
python extract_and_log_metrics.py
```

**Features:**
- Extracts training metrics
- Creates visualization-ready data
- Logs loss curves
- Logs performance metrics (mAP, precision, recall)

---

### 5. Data Storage

#### `mlflow.db` - SQLite Database
**Location:** `/home/ubuntu/YOLOX/mlflow.db`

**Purpose:** Stores all MLFlow runs and metadata

**Auto-created:** When MLFlow server starts

**Size:** Grows with each training run

#### `mlruns/` - Artifacts Directory
**Location:** `/home/ubuntu/YOLOX/mlruns/`

**Purpose:** Stores model artifacts and checkpoints

**Structure:**
```
mlruns/
├── 0/              # Default experiment
├── 1/              # MLflow Demo
├── 2/              # /YOLOX_PPE_Detection (main)
│   ├── run_id_1/
│   │   ├── artifacts/
│   │   │   ├── best_model/
│   │   │   │   └── best_ckpt.pth
│   │   │   └── epoch_checkpoints/
│   │   ├── metrics/
│   │   ├── params/
│   │   └── tags/
│   └── run_id_2/
```

---

### 6. Documentation Files

#### `MLFLOW_GUIDE.md` - Detailed MLFlow Guide
**Location:** `/home/ubuntu/YOLOX/MLFLOW_GUIDE.md`

**Contents:**
- Quick start guide
- Configuration options
- Network access setup
- Training commands
- MLFlow features
- Troubleshooting

#### `TRAINING_WITH_MLFLOW.md` - Complete Training Guide (NEW)
**Location:** `/home/ubuntu/YOLOX/TRAINING_WITH_MLFLOW.md`

**Contents:**
- Quick start (3 steps)
- Training commands
- Viewing results
- Metrics explanation
- File organization
- Advanced usage
- Troubleshooting

#### `README.md` - Main Documentation
**Location:** `/home/ubuntu/YOLOX/README.md`

**Updated sections:**
- MLFlow integration
- Quick start
- Training commands
- Configuration options

---

### 7. Modified Project Files

#### `yolox/core/trainer.py` - Modified Trainer
**Location:** `/home/ubuntu/YOLOX/yolox/core/trainer.py`

**Change made:** Line 136
```python
# Only set CUDA device if not CPU-only
if self.args.devices != 0:
    torch.cuda.set_device(self.local_rank)
```

**Purpose:** Allow CPU-only training without CUDA errors

---

## Complete File List

```
/home/ubuntu/YOLOX/
│
├── Configuration
│   └── .env.mlflow                      # MLFlow environment config
│
├── Setup & Server
│   └── mlflow_setup.py                  # Start MLFlow server
│
├── Training
│   ├── run_train.sh                     # Main training wrapper
│   ├── train_mlflow.sh                  # Alternative wrapper
│   └── tools/train.py                   # Original training script
│
├── Model Registration
│   ├── log_existing_model.py            # Log pre-trained models
│   ├── register_training_run.py         # Register completed training
│   └── extract_and_log_metrics.py       # Extract metrics
│
├── Data Storage
│   ├── mlflow.db                        # SQLite database
│   └── mlruns/                          # Artifacts directory
│
├── Documentation
│   ├── README.md                        # Main documentation
│   ├── MLFLOW_GUIDE.md                  # Detailed setup guide
│   ├── TRAINING_WITH_MLFLOW.md          # Training guide (NEW)
│   └── MLFLOW_FILES_STRUCTURE.md        # This file
│
├── Model Checkpoints
│   └── YOLOX_outputs/yolox_s_ppe/
│       ├── best_ckpt.pth                # Best model
│       └── epoch_*.pth                  # Epoch checkpoints
│
└── Project Code
    └── yolox/core/trainer.py            # Modified for CPU training
```

---

## Quick Reference

### Start MLFlow
```bash
cd /home/ubuntu/YOLOX
python mlflow_setup.py --server
```

### Train Model
```bash
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --fp16
```

### View Results
```
http://localhost:5000
```

### Register Existing Model
```bash
python log_existing_model.py
```

### Log Training Metrics
```bash
python extract_and_log_metrics.py
```

---

## File Purposes Summary

| File | Purpose | Run When |
|------|---------|----------|
| `.env.mlflow` | Configuration | Always used |
| `mlflow_setup.py` | Start server | Once at beginning |
| `run_train.sh` | Train model | Each training |
| `log_existing_model.py` | Register models | After training |
| `register_training_run.py` | Register runs | After training |
| `extract_and_log_metrics.py` | Log metrics | Extract metrics |

---

## Environment Variables

### Set in `.env.mlflow`
```bash
MLFLOW_TRACKING_URI         # Server address
MLFLOW_FLASK_SERVER_SECRET_KEY  # Secret key
MLFLOW_ALLOWED_HOSTS        # Network access
MLFLOW_CORS_ALLOWED_ORIGINS # CORS settings
MLFLOW_EXPERIMENT_NAME      # Experiment ID
```

### Auto-loaded by scripts
```bash
PYTHONPATH                  # Include YOLOX module
```

---

## Database & Artifacts

### SQLite Database (`mlflow.db`)
- Stores: Runs, metrics, parameters, tags
- Size: Grows with each run
- Backup: Copy to safe location
- Reset: Delete and restart server

### Artifacts Directory (`mlruns/`)
- Stores: Model checkpoints, logs
- Size: ~75MB per model checkpoint
- Backup: Important for production models
- Cleanup: Remove old experiment folders

---

## Deployment

### For Production

1. **Copy trained models:**
   ```bash
   cp YOLOX_outputs/yolox_s_ppe/best_ckpt.pth deployment/model.pth
   ```

2. **Export MLFlow database:**
   ```bash
   cp mlflow.db backup/mlflow_backup.db
   cp -r mlruns backup/mlruns_backup/
   ```

3. **Deploy:**
   - Use `best_ckpt.pth` for inference
   - Store MLFlow database for experiment tracking
   - Reference `TRAINING_WITH_MLFLOW.md` for setup

---

**Last Updated:** April 27, 2026

For support, see: `TRAINING_WITH_MLFLOW.md` or `MLFLOW_GUIDE.md`
