# MLFlow Integration - Quick Start

## 🎯 Setup in 3 Steps

### Step 1: Start MLFlow Server
```bash
cd /home/ubuntu/YOLOX/mlflow_integration
python scripts/mlflow_setup.py --server
```

✅ Server ready at: **http://localhost:5000**

### Step 2: Train Your Model
```bash
cd /home/ubuntu/YOLOX
./mlflow_integration/scripts/run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --fp16
```

✅ Training started with MLFlow tracking

### Step 3: View Results
Open: **http://localhost:5000**

✅ See loss curves, metrics, model artifacts!

---

## 📂 Folder Structure

```
mlflow_integration/
├── QUICKSTART.md          ← You are here
├── INDEX.md               ← File index
├── README.md              ← Package overview
│
├── docs/                  ← 📚 Documentation
│   ├── MLFLOW_START_HERE.md
│   ├── TRAINING_WITH_MLFLOW.md
│   ├── MLFLOW_GUIDE.md
│   └── MLFLOW_FILES_STRUCTURE.md
│
├── config/                ← ⚙️ Configuration
│   └── .env.mlflow
│
├── scripts/               ← 🔧 Scripts
│   ├── mlflow_setup.py
│   ├── run_train.sh
│   └── train_mlflow.sh
│
└── tools/                 ← 🛠️ Tools
    ├── log_existing_model.py
    ├── register_training_run.py
    └── extract_and_log_metrics.py
```

---

## 🚀 Common Commands

### Server
```bash
# Start server
cd mlflow_integration
python scripts/mlflow_setup.py --server

# View configuration
python scripts/mlflow_setup.py --show-config

# View training commands
python scripts/mlflow_setup.py --show-commands
```

### Training
```bash
# CPU training
./mlflow_integration/scripts/run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 0 -b 4

# Single GPU
./mlflow_integration/scripts/run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8 --fp16

# Multiple GPUs
./mlflow_integration/scripts/run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 2 -b 16 --fp16
```

### Model Management
```bash
# Register existing model
python mlflow_integration/tools/log_existing_model.py

# Register training run
python mlflow_integration/tools/register_training_run.py

# Extract metrics
python mlflow_integration/tools/extract_and_log_metrics.py
```

---

## 📖 Documentation

| File | Purpose |
|------|---------|
| `docs/MLFLOW_START_HERE.md` | Overview & navigation |
| `docs/TRAINING_WITH_MLFLOW.md` | Complete training guide |
| `docs/MLFLOW_GUIDE.md` | Setup & configuration |
| `docs/MLFLOW_FILES_STRUCTURE.md` | File organization |

---

## 🔄 Typical Workflow

```
1. Start Server
   └─ python scripts/mlflow_setup.py --server

2. Train Model (new terminal)
   └─ ./mlflow_integration/scripts/run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8

3. View Results
   └─ Open http://localhost:5000

4. Register Model
   └─ python mlflow_integration/tools/register_training_run.py

5. Deploy or Compare
   └─ Use best_ckpt.pth from YOLOX_outputs/yolox_s_ppe/
```

---

## ❓ FAQ

**Q: Where's the configuration?**
A: `mlflow_integration/config/.env.mlflow`

**Q: How do I start training?**
A: `./mlflow_integration/scripts/run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 1 -b 8`

**Q: Where are the trained models?**
A: `YOLOX_outputs/yolox_s_ppe/best_ckpt.pth`

**Q: Where is MLFlow data stored?**
A: `mlflow.db` (database) and `mlruns/` (artifacts)

**Q: Can't access UI?**
A: Make sure server is running and use `http://localhost:5000`

---

## 🆘 Troubleshooting

**Server won't start?**
```bash
# Check if port 5000 is in use
lsof -i :5000

# If it is, kill it and restart
kill -9 <PID>
python scripts/mlflow_setup.py --server
```

**Can't see training metrics?**
1. Ensure MLFlow server is running
2. Check training uses `-l mlflow` flag
3. Refresh browser (Ctrl+Shift+R)

**GPU not working?**
```bash
# Use CPU instead
./mlflow_integration/scripts/run_train.sh -l mlflow -f exps/ppe/yolox_s_ppe.py -d 0 -b 4
```

---

## 📚 Need More Info?

- **Beginners:** Read `docs/MLFLOW_START_HERE.md`
- **Training:** Read `docs/TRAINING_WITH_MLFLOW.md`
- **Setup:** Read `docs/MLFLOW_GUIDE.md`
- **Organization:** Read `docs/MLFLOW_FILES_STRUCTURE.md`

---

**Ready? Start with:** `python scripts/mlflow_setup.py --server` 🚀
