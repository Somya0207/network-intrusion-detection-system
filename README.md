# 🛡️ Network Intrusion Detection System (NIDS)

A machine learning-based network intrusion detection system that classifies network flows into 15 categories (14 attack types + benign), explains its predictions with SHAP, serves them through an API and a live dashboard, and includes a real-time packet capture prototype, a payload-level web-attack classifier, and a compare-and-promote retraining pipeline.

**Live demo (simulated live stream on held-out data):** https://network-intrusion-detection-system-eflspv5g9cnxf4rzfwuky2.streamlit.app/

---

## Overview

- **Flow-based multi-class classifier** (Random Forest and XGBoost) trained on CICIDS2017 (2.57M flows after cleaning)
- **Class-imbalance handling:** benign downsampling, class weights, and per-class evaluation instead of accuracy alone
- **Robustness checks:** 5-fold stratified cross-validation, a `Destination Port` ablation, feature-subset tests, calibration, and evaluation at a realistic benign ratio
- **SHAP explainability:** global importance plus live, on-demand per-alert explanations in the dashboard
- **Specialized web-attack model:** character n-gram TF-IDF + Logistic Regression on HTTP payloads, covering attacks that flow statistics cannot see
- **FastAPI inference service** exposing the flow model and the web-attack model
- **Streamlit dashboard** (6 pages) replaying real held-out flows through the model
- **Custom Scapy flow extractor** built from scratch on self-captured traffic
- **Live packet capture prototype** (Scapy) with Slack alerting
- **Retraining pipeline** with compare-and-promote logic
- **Docker support** for the dashboard and the API

---

## Architecture

```
CICIDS2017 raw CSVs (8 files, 2.83M rows)
   │  explore_cicids.py      combine files, strip column names
   ▼
cicids2017_combined.csv
   │  preprocess_cicids.py   per-file cleaning: dtype downcast, label repair,
   │                         inf/NaN removal, de-duplication (2,572,640 rows)
   ▼
cicids2017_cleaned.csv
   │  downsample_benign.py   keep all attacks, ~200K of 2.15M benign rows
   ▼
cicids2017_downsampled.csv (625,740 rows: ~68% attack / ~32% benign)
   │  stratified 80/20 split (500,592 train / 125,148 test)
   ▼
Random Forest ──┐
                ├─► SHAP / confusion matrices ─► Streamlit dashboard (Random Forest)
XGBoost ────────┘                             ─► FastAPI service (XGBoost)
                                              ─► live_capture.py (XGBoost)

HTTP payloads (CSIC 2010-derived) ─► URL-decode ─► char n-gram TF-IDF ─► Logistic Regression ─► /predict_web_attack

Own pcaps (Nmap SYN scan + benign) ─► extract_features.py ─► traffic_features.csv

Live NIC ─► Scapy sniffer ─► flow reconstruction ─► model ─► console + Slack (high-severity only)
```

Important: the dashboard serves the **Random Forest** (`nids_model.pkl`), while the API and live capture serve **XGBoost** (`nids_model_xgboost.pkl`). The dashboard does not call the API; both load model files directly.

---

## Results

### Data

| Stage | Rows |
|---|---|
| CICIDS2017 raw | 2,830,743 |
| After cleaning (inf/NaN and duplicates removed) | 2,572,640 |
| After benign downsampling (training set source) | 625,740 |
| Train / test split (stratified) | 500,592 / 125,148 |

The test set keeps the same artificial class ratio as the downsampled data (about two-thirds attacks); see the realistic-ratio evaluation below.

### Model comparison (test set, 125,148 flows)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Random Forest (baseline, class-weighted) | 99.66% | 0.872 |
| Random Forest (tuned, n=300, depth=30, min_samples_leaf=2, max_features=0.3) | 99.81% | 0.878 |
| XGBoost | **99.82%** | **0.897** |

Accuracy is dominated by the large classes, so **macro F1** (all classes weighted equally) is the more informative number. XGBoost has the highest macro F1, but the difference is within cross-validation noise (see below): its gains over Random Forest come mostly from the rarest classes, which have very few test samples.

### Where the model is weak

| Class | Test samples | RF recall | XGBoost recall |
|---|---|---|---|
| Heartbleed | 2 | 1.00 | 1.00 |
| Infiltration | 7 | 0.43 (3/7) | 0.57 (4/7) |
| Web Attack - SQL Injection | 4 | 0.25 (1/4) | 0.50 (2/4) |
| Web Attack - XSS | 130 | 0.38 | 0.24 |

- With 2 to 7 test samples, one extra correct prediction moves recall by 14 to 25 points. These rare-class numbers are **not statistically reliable**.
- Web Attack Brute Force and XSS remain hard (F1 about 0.8 and 0.3 to 0.4): they look nearly identical to each other and to normal HTTP at the flow-statistics level. This is why the payload-based web-attack model exists (below).

### Robustness checks (Random Forest, training set only, 5-fold stratified CV)

| Experiment | Macro F1 |
|---|---|
| All 78 features | 0.870 ± 0.039 |
| Without `Destination Port` | 0.863 ± 0.041 |
| Top 10 / 20 / 40 features | 0.872 / 0.855 / 0.873 |

- **`Destination Port` ablation:** it is the top feature by importance, but removing it changes macro F1 by only 0.007 (well inside the ±0.04 fold-to-fold spread), so the model does not rely on a port-number shortcut.
- **Feature subsets:** 10 features match the full 78 within noise, so a reduced feature set is viable for live capture.
- **Calibration:** sigmoid calibration did not improve log loss (0.00878 → 0.00896) and was not adopted.
- **Realistic benign ratio:** after reweighting benign test rows (about 10.7×) to restore the original class share, Bot precision drops from 0.95 to 0.62. This quantifies the false-alarm cost that the balanced test set hides. Real networks are even more benign-dominated.

---

## Explainability (SHAP)

- **Global importance:** [`shap_summary.png`](shap_summary.png) (Random Forest) and [`shap_summary_xgb.png`](shap_summary_xgb.png) (XGBoost, stratified 50-per-class sample).
- **Live per-alert explanations:** the dashboard's "Explain an Alert" panel computes SHAP values on demand for the selected flow and shows the top features pushing the prediction toward or away from the predicted class.
- **Confusion matrices:** linear, log-scale (reveals rare-class errors), and row-normalized (= per-class recall) for both models: `confusion_matrix*.png` (Random Forest) and `confusion_matrix*_xgb.png` (XGBoost).

SHAP explains what the *model* relies on; it does not prove causality, and correlated features share credit.

---

## Web-attack payload classifier

Flow statistics describe how traffic behaves, not what it contains, so SQL injection and XSS are hard to detect from flow features alone. A separate model classifies HTTP payloads directly.

- **Data:** 31,067 labeled payloads (`payload_full.csv`, derived from CSIC 2010): normal, sqli, xss, cmdi, path-traversal
- **Model:** character-level TF-IDF (2 to 4-grams, 5,000 features) + class-weighted Logistic Regression, saved as `web_attack_model.pkl` and `web_attack_vectorizer.pkl`
- **Accuracy:** 99.84% on a stratified held-out split (SQLi recall 1.00)
- **Leakage check:** no exact duplicate payloads across train and test
- **Interpretability check:** the highest-weighted n-grams for sqli, xss and path-traversal correspond to real syntax (`' or `, `><`, `../`); a few fragments (such as the literal string `xss`) are dataset artifacts
- **Evasion test:** URL-encoded SQL injection was initially classified as normal (0.89 confidence). The API now URL-decodes payloads (up to two layers) before classification, and the same payload is classified as sqli (0.985)

**Caveats:** the dataset is synthetic and template-based, so 99.84% says more about the dataset than about real-world robustness. Only encoding evasion was tested. In a real deployment, payloads would have to come from a point that sees decrypted HTTP (a reverse proxy or WAF), since flow capture never sees payloads. This model complements rule-based WAFs; it does not replace them.

---

## Custom packet capture

**1. Offline flow extraction** ([`extract_features.py`](extract_features.py)):
- Self-captured benign traffic and a real Nmap SYN scan (`tcpdump` + Nmap) in an isolated lab
- Custom flow reconstruction: canonicalized bidirectional 5-tuple, 5-second inactivity timeout, and time-window features (for example, distinct destination ports contacted by one source in a trailing 2 seconds, which averaged about 0 for benign flows and about 144 for scan flows)
- The two captures are tiny and come from different contexts (11 benign vs 13,485 scan flows), so this demonstrates the pipeline and feature engineering, not a generalizable classifier. CICIDS2017 is the primary training source.

**2. Real-time capture prototype** ([`live_capture.py`](live_capture.py)):
- Scapy sniffer (Npcap on Windows, raw sockets on Linux), flow reconstruction with an idle timeout, model inference, and Slack alerts for high-severity classes above a fixed confidence threshold
- **Limitation:** only 4 of the 78 training features are populated live (duration, packet count, byte count, destination port) and the other 74 are set to zero, with no forward/backward direction split. Live predictions therefore demonstrate the real-time architecture, not detection accuracy. The feature-subset result above suggests the fix: train a model on features that can be computed exactly from live packets.

---

## Inference API

[`api.py`](api.py) (FastAPI, XGBoost + web-attack model). Interactive docs at `/docs`.

| Endpoint | Description |
|---|---|
| `GET /` | Health check |
| `GET /classes` | The 15 flow-classification labels |
| `POST /predict` | Flow features → predicted class + confidence |
| `POST /predict_sample` | Predicts a random held-out sample row (demo) |
| `POST /predict_web_attack` | HTTP payload → normal / sqli / xss / cmdi / path-traversal + confidence (payload is URL-decoded first) |

`confidence` is the model's highest class probability. It is **not calibrated** and should not be read as a true probability of correctness.

---

## Dashboard

[`app.py`](app.py) is a Streamlit app with six pages (Dashboard, Alerts, Traffic Monitor, System Analytics, Reports, Settings).

- Replays flows from `dashboard_sample_data.csv` (drawn only from the **held-out test split**: 1,200 benign rows plus up to 40 per attack class, so every class is represented) through the Random Forest, and computes SHAP explanations live.
- **Real:** predictions, confidence values, severity counts (severity is a hand-written class→priority rule), SHAP explanations, evaluation images.
- **Illustrative:** source/destination IPs and timestamps (the dataset has none; first 15 timestamps are randomly backdated).
- KPI cards count non-benign predictions only ("Threats Detected"); their trend lines and percentage changes are computed from the session's alerts (second half vs first half of the session), so they are noisy while the session is small. The donuts and the alert table include benign flows.

---

## Retraining pipeline

[`retrain_pipeline.py`](retrain_pipeline.py) implements champion/challenger promotion for the Random Forest:

1. Load base training data (optionally merged with newly labeled data)
2. Train a candidate model
3. Score the candidate and the deployed model on the same test split
4. Promote the candidate only if its accuracy is at least as good; the old model is backed up with a timestamp first

Known weaknesses: it manages only the Random Forest (the API serves XGBoost), it compares on accuracy rather than macro F1, and re-splitting after merging new data lets the old model see rows that are now in the test set. Planned fix: a frozen holdout set, macro F1 plus an accuracy floor, atomic model replacement, and a schema check on new data.

---

## Tech stack

| Category | Tools |
|---|---|
| Data | CICIDS2017, CSIC 2010-derived HTTP payloads, self-captured pcap |
| Feature engineering | Python, Pandas, NumPy, Scapy |
| Modeling | scikit-learn (Random Forest, Logistic Regression, TF-IDF), XGBoost |
| Explainability | SHAP |
| Dashboard | Streamlit, Plotly |
| API | FastAPI, Uvicorn, Pydantic |
| Live capture | Scapy (Npcap on Windows) |
| Alerting | Slack incoming webhooks |
| Packaging | Docker, Docker Compose |

---

## Project structure

```
├── app.py                       # Streamlit dashboard (Random Forest)
├── api.py                       # FastAPI service (XGBoost + web-attack model)
├── live_capture.py              # Live capture prototype + Slack alerts
├── explore_cicids.py            # Combine the 8 raw CICIDS2017 CSVs
├── preprocess_cicids.py         # Memory-safe cleaning (chunked per file)
├── downsample_benign.py         # Benign downsampling (keeps all attacks)
├── check_labels.py              # Label-count check after cleaning
├── check_features.py            # Sanity check of the custom flow extractor
├── extract_features.py          # Custom Scapy flow-feature extractor
├── train_model.py               # Random Forest baseline
├── train_model_v2.py            # CV, ablation, tuning, calibration, realistic-ratio eval
├── train_xgboost.py             # XGBoost + comparison with Random Forest
├── evaluate_model.py            # SHAP + confusion matrices (Random Forest)
├── evaluate_xgboost.py          # SHAP + confusion matrices (XGBoost)
├── train_web_attack_model.py    # HTTP-payload classifier
├── check_web_model.py           # Leakage, top n-grams, evasion checks
├── retrain_pipeline.py          # Compare-and-promote retraining
├── make_sample_data.py          # Builds dashboard_sample_data.csv from the test split
├── nids_model.pkl               # Random Forest
├── nids_model_xgboost.pkl       # XGBoost
├── label_encoder.pkl            # Label encoder for XGBoost
├── web_attack_model.pkl / web_attack_vectorizer.pkl
├── dashboard_sample_data.csv    # Held-out sample used by the dashboard
├── payload_full.csv             # HTTP payload dataset
├── normal_traffic.pcap / portscan_traffic.pcap / traffic_features.csv
├── confusion_matrix*.png / shap_summary*.png
├── Dockerfile / docker-compose.yml / .dockerignore
├── requirements.txt
└── .env                         # Slack webhook URL (not committed)
```

---

## Run it

### Docker (dashboard + API)

```bash
git clone https://github.com/Somya0207/network-intrusion-detection-system.git
cd network-intrusion-detection-system

docker compose up --build
```

- Dashboard: http://localhost:8501
- API docs: http://localhost:8000/docs

Stop with `docker compose down`. No dataset download is needed; the image contains the trained models and the small held-out sample.

**Live capture in Docker (Linux hosts only):** the capture container needs the host network and raw-socket capabilities:

```bash
# optional: create .env with SLACK_WEBHOOK_URL=...
docker compose --profile capture up --build capture
```

Docker Desktop on Windows and macOS runs containers in a VM, so the container would see the VM's network, not your real interface. On Windows, run `python live_capture.py` natively with Npcap installed (as administrator).

### Without Docker

```bash
pip install -r requirements.txt

streamlit run app.py              # dashboard
uvicorn api:app --reload          # API
python live_capture.py            # live capture (admin rights; Npcap on Windows)
```

### Retraining from scratch (optional)

Download CICIDS2017 `MachineLearningCSV.zip` from https://www.unb.ca/cic/datasets/ids-2017.html, extract it into `MachineLearningCVE/`, then run in order:

```bash
python explore_cicids.py
python preprocess_cicids.py
python downsample_benign.py
python train_model.py
python train_xgboost.py
python evaluate_model.py
python evaluate_xgboost.py
python make_sample_data.py
python train_model_v2.py          # CV, ablation, tuning (long-running)
```

Slack alerting: create `.env` with `SLACK_WEBHOOK_URL=your_webhook_url`.

---

## Known limitations

- **Dataset:** CICIDS2017 is lab-generated and dated, has known labeling and duplicate issues, and random splits can place near-duplicate flows from one attack session in both train and test, which can inflate scores. The ML-ready CSVs carry no timestamps, so a time- or session-aware split was not possible.
- **Class prior:** training and test data are about two-thirds attacks; real traffic is overwhelmingly benign, so real-world precision and false-alarm rates would be worse (see the realistic-ratio result).
- **Rare classes:** Heartbleed, SQL Injection and Infiltration have 11, 21 and 36 samples in total, so their metrics are unreliable.
- **`Destination Port`** is a feature; the ablation suggests the model does not depend on it, but this was measured only on CICIDS2017.
- **Live capture** populates only 4 of the 78 features, so it demonstrates the architecture, not accuracy. It also lacks locking between its two threads, FIN/RST flow termination, and alert de-duplication.
- **Confidence scores are uncalibrated** and the Slack threshold is fixed, not tuned.
- **Dashboard** uses synthetic IPs and timestamps, its KPI trend lines are noisy while the session is small, and it serves the Random Forest while the API serves XGBoost.
- **Web-attack model:** trained on a synthetic dataset; only URL-encoding evasion was tested; it needs decrypted payloads.
- **Retraining pipeline:** see the weaknesses listed above.
- **Model files** are pickles: only load models you created, and keep scikit-learn / XGBoost versions identical to the ones used for training.

## Future work

- Train a live-capture model on features that can be computed exactly from packets (the 10-feature result supports this)
- Time- or session-aware evaluation using the `TrafficLabelling` version of CICIDS2017
- Incident-level alert aggregation per source IP; tuned, per-class alert thresholds
- Frozen-holdout, macro-F1-based retraining with drift monitoring
- Move the dashboard to XGBoost and regenerate its evaluation artifacts

---

## Author

Somya Neema. Built as an end-to-end project in network security and applied machine learning, from raw packet capture through modeling, explainability, serving and packaging.