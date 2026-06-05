# Zero-Trust ML Security Framework — Web Application

A real-time web dashboard for detecting, mitigating, and visualizing
Data Poisoning and Label Flipping attacks on machine learning pipelines.

## Quick Start (3 steps)

### Step 1 — Install dependencies
```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate it
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS / Linux

# Install
pip install -r requirements.txt
```

### Step 2 — Start the server
```bash
python app.py
```

### Step 3 — Open your browser
```
http://127.0.0.1:5000
```

Anyone on your local network can also visit:
```
http://<your-ip-address>:5000
```

---

## How to Use the Dashboard

1. **Choose Attack Type** — Data Poisoning, Label Flipping, or Combined
2. **Set Attack Intensity** — drag the sliders for poison/flip fraction
3. **Click ▶ Run Pipeline** — watch the live log stream in real time
4. **View Results** — tabs show Performance, Anomaly, Integrity, Runtime, Charts

## Tabs Explained

| Tab | Contents |
|-----|----------|
| 📋 Live Log | Real-time streaming log from the pipeline |
| 📊 Performance | Baseline vs Poisoned vs Defended model metrics |
| 🔍 Anomaly | Breakdown of all 4 detection methods + precision/recall |
| 🔐 Integrity | SHA-256 hash registry + tamper detection demo |
| 📡 Runtime | Normal vs adversarial batch monitoring results |
| 📈 Charts | All 4 generated matplotlib charts |

## Project Structure

```
zt_webapp/
├── app.py              ← Flask server + SSE streaming routes
├── config.py           ← All configurable parameters
├── requirements.txt
├── src/
│   └── pipeline.py     ← Full ML security pipeline (all 5 layers)
├── templates/
│   └── index.html      ← Single-page dashboard UI
├── data/               ← Auto-created (datasets, hash registry)
└── models/             ← Auto-created (saved model)
```

## Security Layers

| Layer | What it does |
|-------|-------------|
| 1 — Dataset Validation | Checks missing values, class balance, feature variance, label validity |
| 2 — Anomaly Detection | Isolation Forest + Z-Score + IQR + kNN label consistency |
| 3 — Data Cleaning | Remove outliers, Winsorize, Robust Scale, Label Correction |
| 4 — Integrity Verification | SHA-256 hash fingerprinting; detects any tampering |
| 5 — Runtime Monitoring | Prediction drift, confidence floor, covariate shift detection |
