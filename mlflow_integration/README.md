# MLFlow Integration - Complete Package

This folder contains everything you need to integrate MLFlow with YOLOX for experiment tracking and model management.

## 📦 What's Inside

```
mlflow_integration/
├── Documentation
│   ├── README.md (this file)
│   ├── MLFLOW_START_HERE.md          ⭐ START HERE
│   ├── TRAINING_WITH_MLFLOW.md       📖 Complete guide
│   ├── MLFLOW_GUIDE.md               🔧 Technical details
│   └── MLFLOW_FILES_STRUCTURE.md     📋 File organization
│
├── Configuration
│   └── .env.mlflow                   # MLFlow settings
│
├── Setup & Server
│   ├── mlflow_setup.py               # Start server
│   ├── run_train.sh                  # Main training wrapper
│   └── train_mlflow.sh               # Alternative wrapper
│
└── Model Management
    ├── log_existing_model.py         # Register pre-trained models
    ├── register_training_run.py      # Register training runs
    └── extract_and_log_metrics.py    # Extract and log metrics
```

## 🚀 Quick Start

### 1. Start MLFlow Server
```bash
cd /home/ubuntu/YOLOX/mlflow_integration
python mlflow_setup.py --server
```

**Access:** http://localhost:5000

### 2. Train Your Model
```bash
cd /home/ubuntu/YOLOX
./mlflow_integration/run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --fp16
```

### 3. View Results
Open browser: **http://localhost:5000**

## 📖 Documentation Guide

### For Beginners
1. Read: **MLFLOW_START_HERE.md** (overview)
2. Read: **TRAINING_WITH_MLFLOW.md** (complete guide)
3. Follow: Quick Start section

### For Details
1. **MLFLOW_GUIDE.md** - Setup and configuration
2. **MLFLOW_FILES_STRUCTURE.md** - File organization
3. **TRAINING_WITH_MLFLOW.md** - All features

### For Troubleshooting
See the "Troubleshooting" section in:
- TRAINING_WITH_MLFLOW.md
- MLFLOW_GUIDE.md

## 📋 File Reference

### Configuration
| File | Purpose |
|------|---------|
| `.env.mlflow` | MLFlow environment variables |

### Scripts
| File | Purpose | Usage |
|------|---------|-------|
| `mlflow_setup.py` | Start MLFlow server | `python mlflow_setup.py --server` |
| `run_train.sh` | Train with MLFlow | `./run_train.sh -l mlflow -f ...` |
| `train_mlflow.sh` | Alternative training | `./train_mlflow.sh -l mlflow -f ...` |
| `log_existing_model.py` | Register models | `python log_existing_model.py` |
| `register_training_run.py` | Register runs | `python register_training_run.py` |
| `extract_and_log_metrics.py` | Extract metrics | `python extract_and_log_metrics.py` |

## 🔧 Common Commands

### Server Management
```bash
# Start server
python mlflow_setup.py --server

# View configuration
python mlflow_setup.py --show-config

# Show training commands
python mlflow_setup.py --show-commands
```

### Training
```bash
# CPU training
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 0 -b 4

# Single GPU
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --fp16

# Multiple GPUs
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 2 -b 16 --fp16

# Resume training
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --resume -c path/to/checkpoint.pth
```

### Model Management
```bash
# Register pre-trained model
python log_existing_model.py

# Register completed training
python register_training_run.py

# Extract and log metrics
python extract_and_log_metrics.py
```

## 📊 Features

### Experiment Tracking
- Real-time metrics logging
- Training and validation loss curves
- Performance metrics (mAP, precision, recall)
- System metrics (GPU/CPU usage)
- Model artifacts and checkpoints

### Model Management
- Model versioning
- Experiment comparison
- Artifact storage
- Training history

### Dashboard
- Interactive metrics visualization
- Run comparison
- Parameter tuning tracking
- Model selection for deployment

## 🎯 Typical Workflow

```
1. Start MLFlow server
   └─ python mlflow_setup.py --server

2. Train model with tracking
   └─ ./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8

3. View metrics in MLFlow UI
   └─ Open http://localhost:5000

4. Register best model
   └─ python register_training_run.py

5. Deploy or compare runs
   └─ Extract models from mlruns/
```

## 📁 File Structure

### After Running Scripts

```
/home/ubuntu/YOLOX/
├── mlflow_integration/          # This folder
│   ├── README.md
│   ├── .env.mlflow
│   ├── mlflow_setup.py
│   ├── run_train.sh
│   ├── train_mlflow.sh
│   ├── log_existing_model.py
│   ├── register_training_run.py
│   ├── extract_and_log_metrics.py
│   └── Documentation/
│       ├── MLFLOW_START_HERE.md
│       ├── TRAINING_WITH_MLFLOW.md
│       ├── MLFLOW_GUIDE.md
│       └── MLFLOW_FILES_STRUCTURE.md
│
├── mlflow.db                    # Auto-created database
├── mlruns/                      # Auto-created artifacts
├── YOLOX_outputs/               # Training outputs
│   └── yolox_s_ppe/
│       ├── best_ckpt.pth
│       └── epoch_*.pth
└── ...rest of YOLOX files...
```

## 🔐 Configuration

Edit `.env.mlflow` to customize:

```bash
# Server configuration
MLFLOW_TRACKING_URI=http://0.0.0.0:5000
MLFLOW_FLASK_SERVER_SECRET_KEY=your-secret-key

# Network configuration
MLFLOW_ALLOWED_HOSTS=*
MLFLOW_CORS_ALLOWED_ORIGINS=*

# Experiment configuration
MLFLOW_EXPERIMENT_NAME=/YOLOX_PPE_Detection

# Logging options
YOLOX_MLFLOW_LOG_MODEL_ARTIFACTS=True
YOLOX_MLFLOW_LOG_MODEL_PER_n_EPOCHS=5
MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING=True
```

## ⚠️ Important Notes

### Model Storage
- **Training outputs:** `/home/ubuntu/YOLOX/YOLOX_outputs/yolox_s_ppe/`
- **MLFlow artifacts:** `/home/ubuntu/YOLOX/mlruns/`
- **Backup regularly:** Copy both directories before major changes

### Database
- **Location:** `/home/ubuntu/YOLOX/mlflow.db`
- **Auto-created:** When server starts
- **Backup:** Copy before resetting

### Security
- **Secret key:** Change `MLFLOW_FLASK_SERVER_SECRET_KEY` for production
- **Network:** Restrict `MLFLOW_ALLOWED_HOSTS` in production
- **CORS:** Change `MLFLOW_CORS_ALLOWED_ORIGINS` to specific domains

## 🆘 Troubleshooting

### Port Already in Use
```bash
# Find process on 5000
lsof -i :5000

# Kill it
kill -9 <PID>

# Restart
python mlflow_setup.py --server
```

### Can't See Metrics
1. Ensure MLFlow server is running
2. Check training uses `-l mlflow` flag
3. Refresh browser (Ctrl+Shift+R)
4. Check database: `ls -la mlflow.db`

### GPU Issues
```bash
# Use CPU instead
./run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 0 -b 4
```

For more troubleshooting, see:
- TRAINING_WITH_MLFLOW.md
- MLFLOW_GUIDE.md

## 📚 Further Reading

1. **MLFLOW_START_HERE.md** - Quick overview and navigation
2. **TRAINING_WITH_MLFLOW.md** - Complete training guide with examples
3. **MLFLOW_GUIDE.md** - Detailed setup and configuration
4. **MLFLOW_FILES_STRUCTURE.md** - File organization and purposes

## 🎓 Learning Resources

- Official MLFlow: https://mlflow.org/docs/latest/
- YOLOX GitHub: https://github.com/Megvii-BaseDetection/YOLOX
- MLFlow Tutorials: https://mlflow.org/docs/latest/tutorials.html

## 📞 Support

For issues or questions:
1. Check the troubleshooting sections in documentation
2. Review `.env.mlflow` configuration
3. Verify MLFlow server is running
4. Check database and artifacts exist

## 📝 Version Info

- **Created:** April 27, 2026
- **YOLOX Version:** Latest
- **MLFlow Version:** 2.x+
- **Python Version:** 3.8+

## ✅ Checklist

- [ ] Read MLFLOW_START_HERE.md
- [ ] Read TRAINING_WITH_MLFLOW.md
- [ ] Start MLFlow server
- [ ] Train a model
- [ ] View metrics in UI
- [ ] Register best model
- [ ] Review MLFLOW_FILES_STRUCTURE.md

---

**Happy Training! 🚀**

For quick start, see: **MLFLOW_START_HERE.md**
