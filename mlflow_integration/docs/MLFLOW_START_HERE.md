# 🚀 MLFlow Integration - START HERE

## Quick Navigation

**Choose your path:**

### 👶 I'm New - Start Here
1. Read: [`TRAINING_WITH_MLFLOW.md`](./TRAINING_WITH_MLFLOW.md) - Complete beginner guide
2. Follow: **Quick Start (3 Steps)** section
3. Start training and view results

### 📚 I Need Details
1. Read: [`MLFLOW_GUIDE.md`](./MLFLOW_GUIDE.md) - Detailed setup guide
2. Check: [`MLFLOW_FILES_STRUCTURE.md`](./MLFLOW_FILES_STRUCTURE.md) - File organization

### 🔧 I'm Troubleshooting
See: **Troubleshooting** section in [`TRAINING_WITH_MLFLOW.md`](./TRAINING_WITH_MLFLOW.md)

### 📖 I Want All Details
1. [`README.md`](./README.md) - Main project documentation
2. [`MLFLOW_GUIDE.md`](./MLFLOW_GUIDE.md) - MLFlow setup details
3. [`TRAINING_WITH_MLFLOW.md`](./TRAINING_WITH_MLFLOW.md) - Training guide
4. [`MLFLOW_FILES_STRUCTURE.md`](./MLFLOW_FILES_STRUCTURE.md) - File organization

---

## 3-Step Quick Start

### Step 1: Start MLFlow Server
```bash
cd /home/ubuntu/YOLOX
python mlflow_setup.py --server
```

✅ Server running at: **http://localhost:5000**

### Step 2: Train Your Model
```bash
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --fp16
```

✅ Training started with MLFlow tracking

### Step 3: View Results
Open browser: **http://localhost:5000**

✅ See loss curves, metrics, model artifacts!

---

## What's Included

### 📋 Documentation (4 files)
- `README.md` - Main docs
- `MLFLOW_GUIDE.md` - Detailed setup
- `TRAINING_WITH_MLFLOW.md` - Training guide (START HERE)
- `MLFLOW_FILES_STRUCTURE.md` - File organization

### ⚙️ Configuration (1 file)
- `.env.mlflow` - MLFlow settings

### 🎯 Scripts (5 files)
- `mlflow_setup.py` - Start server
- `run_train.sh` - Train model
- `train_mlflow.sh` - Alternative training
- `log_existing_model.py` - Register models
- `register_training_run.py` - Register runs
- `extract_and_log_metrics.py` - Log metrics

### 💾 Data (2 directories)
- `mlflow.db` - Database
- `mlruns/` - Model artifacts

---

## File Quick Reference

| Need | File | Command |
|------|------|---------|
| Start server | `mlflow_setup.py` | `python mlflow_setup.py --server` |
| Train model | `run_train.sh` | `./run_train.sh -l mlflow ...` |
| Log existing model | `log_existing_model.py` | `python log_existing_model.py` |
| View metrics | Browser | `http://localhost:5000` |
| Setup guide | `MLFLOW_GUIDE.md` | Read file |
| Training guide | `TRAINING_WITH_MLFLOW.md` | Read file |
| Organization | `MLFLOW_FILES_STRUCTURE.md` | Read file |

---

## Common Tasks

### Train & Track Metrics
```bash
# 1. Start server
python mlflow_setup.py --server

# 2. Train (in another terminal)
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8

# 3. View results
# Open: http://localhost:5000
```

### Register Pre-trained Model
```bash
python log_existing_model.py
```

### Extract Training Metrics
```bash
python extract_and_log_metrics.py
```

### View Training Loss & Metrics
1. Go to: http://localhost:5000
2. Click on your training run
3. View "Model metrics" tab

---

## Troubleshooting Quick Links

**Can't access MLFlow UI?**
→ See: `MLFLOW_GUIDE.md` - "Troubleshooting"

**Training not showing metrics?**
→ See: `TRAINING_WITH_MLFLOW.md` - "Can't See Training Metrics"

**GPU not working?**
→ See: `TRAINING_WITH_MLFLOW.md` - "GPU Not Being Used"

**Port already in use?**
→ See: `MLFLOW_GUIDE.md` - "MLFlow Server Won't Start"

---

## Where to Find Things

### 📊 View Metrics
- **Browser:** http://localhost:5000
- **Tab:** "Model metrics"
- **Graphs:** Loss, mAP, Precision, Recall

### 💾 Model Files
- **Location:** `/home/ubuntu/YOLOX/YOLOX_outputs/yolox_s_ppe/`
- **Best model:** `best_ckpt.pth`
- **Checkpoints:** `epoch_*.pth`

### 📝 Configuration
- **File:** `.env.mlflow`
- **Settings:** Tracking URI, Secret key, CORS

### 🗄️ Database
- **File:** `mlflow.db` (auto-created)
- **Backup:** Copy before major changes

---

## Next Steps

1. ✅ Read: [`TRAINING_WITH_MLFLOW.md`](./TRAINING_WITH_MLFLOW.md)
2. ✅ Start: `python mlflow_setup.py --server`
3. ✅ Train: `./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8`
4. ✅ View: http://localhost:5000
5. ✅ Deploy: Use `best_ckpt.pth` from training

---

## Key Concepts

### What is MLFlow?
- **Experiment tracking** - Records all training runs
- **Metrics logging** - Saves loss, accuracy, etc.
- **Model registry** - Manages model versions
- **Artifact storage** - Stores checkpoints and logs

### What gets tracked?
- ✅ Training loss over time
- ✅ Validation metrics (mAP, precision, recall)
- ✅ Model parameters and configuration
- ✅ GPU/CPU usage
- ✅ Model checkpoints

### How to interpret results?
- **Loss decreasing** = Good training
- **mAP increasing** = Model getting better
- **Precision high** = Few false positives
- **Recall high** = Few false negatives

---

## File Structure

```
/home/ubuntu/YOLOX/
├── Documentation
│   ├── MLFLOW_START_HERE.md          ← You are here
│   ├── TRAINING_WITH_MLFLOW.md       ← Read this first
│   ├── MLFLOW_GUIDE.md
│   ├── MLFLOW_FILES_STRUCTURE.md
│   └── README.md
│
├── Setup & Configuration
│   ├── .env.mlflow
│   ├── mlflow_setup.py
│   ├── run_train.sh
│   └── train_mlflow.sh
│
├── Model Management
│   ├── log_existing_model.py
│   ├── register_training_run.py
│   └── extract_and_log_metrics.py
│
├── Data Storage
│   ├── mlflow.db (auto-created)
│   └── mlruns/ (auto-created)
│
└── Training
    ├── tools/train.py (original)
    ├── YOLOX_outputs/yolox_s_ppe/
    │   ├── best_ckpt.pth
    │   └── epoch_*.pth
    └── exps/ppe/yolox_s_ppe.py (config)
```

---

## Support & Help

### 📖 Read Documentation
1. Start: [`TRAINING_WITH_MLFLOW.md`](./TRAINING_WITH_MLFLOW.md)
2. Details: [`MLFLOW_GUIDE.md`](./MLFLOW_GUIDE.md)
3. Files: [`MLFLOW_FILES_STRUCTURE.md`](./MLFLOW_FILES_STRUCTURE.md)

### ❓ Ask Questions
- Check: Troubleshooting sections in docs
- Review: `.env.mlflow` configuration
- Test: `python mlflow_setup.py --show-config`

### 🔍 Debug Issues
```bash
# Check server running
ps aux | grep mlflow

# Check database
ls -la mlflow.db

# Check artifacts
ls -la mlruns/

# Check config
python mlflow_setup.py --show-config
```

---

**Ready to get started? → Read [`TRAINING_WITH_MLFLOW.md`](./TRAINING_WITH_MLFLOW.md)**

**Questions? → Check [`MLFLOW_GUIDE.md`](./MLFLOW_GUIDE.md) Troubleshooting**

**Happy Training! 🚀**
