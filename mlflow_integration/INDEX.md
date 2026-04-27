# MLFlow Integration - File Index

## 📂 Folder Structure

```
mlflow_integration/
├── INDEX.md                    # This file
├── README.md                   # Package overview
│
├── docs/                       # 📚 Documentation
│   ├── MLFLOW_START_HERE.md   ⭐ START HERE
│   ├── TRAINING_WITH_MLFLOW.md
│   ├── MLFLOW_GUIDE.md
│   └── MLFLOW_FILES_STRUCTURE.md
│
├── config/                     # ⚙️ Configuration
│   └── .env.mlflow
│
├── scripts/                    # 🔧 Scripts
│   ├── mlflow_setup.py
│   ├── run_train.sh
│   └── train_mlflow.sh
│
└── tools/                      # 🛠️ Tools
    ├── log_existing_model.py
    ├── register_training_run.py
    └── extract_and_log_metrics.py
```

## 🚀 Getting Started

### Step 1: Read Documentation
```
docs/MLFLOW_START_HERE.md      ← START HERE
```

### Step 2: Setup
```bash
cd /home/ubuntu/YOLOX/mlflow_integration
python scripts/mlflow_setup.py --server
```

### Step 3: Train
```bash
cd /home/ubuntu/YOLOX
./mlflow_integration/scripts/run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8
```

### Step 4: View Results
```
http://localhost:5000
```

## 📖 Documentation Files

| File | Purpose | Read When |
|------|---------|-----------|
| **MLFLOW_START_HERE.md** | Quick overview & navigation | First time |
| **TRAINING_WITH_MLFLOW.md** | Complete training guide | Learn how to train |
| **MLFLOW_GUIDE.md** | Technical setup details | Need specifics |
| **MLFLOW_FILES_STRUCTURE.md** | File organization | Understand structure |

## 🔧 Script Files

| File | Location | Purpose |
|------|----------|---------|
| `mlflow_setup.py` | `scripts/` | Start MLFlow server |
| `run_train.sh` | `scripts/` | Main training wrapper |
| `train_mlflow.sh` | `scripts/` | Alternative training |
| `log_existing_model.py` | `tools/` | Register models |
| `register_training_run.py` | `tools/` | Register runs |
| `extract_and_log_metrics.py` | `tools/` | Extract metrics |

## ⚙️ Configuration Files

| File | Location | Purpose |
|------|----------|---------|
| `.env.mlflow` | `config/` | MLFlow settings |

## 📋 Quick Commands

### Server
```bash
python scripts/mlflow_setup.py --server
```

### Training
```bash
./scripts/run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8
```

### Model Management
```bash
python tools/log_existing_model.py
python tools/register_training_run.py
python tools/extract_and_log_metrics.py
```

## 🎯 Common Workflows

### Train & Track
```bash
# Terminal 1: Start server
python scripts/mlflow_setup.py --server

# Terminal 2: Train model
./scripts/run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8

# Browser: View results
http://localhost:5000
```

### Register Existing Model
```bash
python tools/log_existing_model.py
```

### Extract Metrics
```bash
python tools/extract_and_log_metrics.py
```

## 📁 Where Files Go

### MLFlow Data (Auto-created in /home/ubuntu/YOLOX/)
- `mlflow.db` - Database
- `mlruns/` - Model artifacts

### Training Output (Auto-created in /home/ubuntu/YOLOX/)
- `YOLOX_outputs/yolox_s_ppe/best_ckpt.pth` - Best model
- `YOLOX_outputs/yolox_s_ppe/epoch_*.pth` - Checkpoints

## 🔐 Configuration

Edit `config/.env.mlflow` to customize MLFlow settings

## 🆘 Need Help?

1. **Getting Started** → Read `docs/MLFLOW_START_HERE.md`
2. **Training Issues** → Read `docs/TRAINING_WITH_MLFLOW.md`
3. **Setup Questions** → Read `docs/MLFLOW_GUIDE.md`
4. **File Structure** → Read `docs/MLFLOW_FILES_STRUCTURE.md`

## ✅ Checklist

- [ ] Read `docs/MLFLOW_START_HERE.md`
- [ ] Run `python scripts/mlflow_setup.py --server`
- [ ] Train model with `./scripts/run_train.sh -l mlflow ...`
- [ ] View metrics at `http://localhost:5000`
- [ ] Review `docs/MLFLOW_FILES_STRUCTURE.md`

---

**Start here:** `docs/MLFLOW_START_HERE.md` 📖
