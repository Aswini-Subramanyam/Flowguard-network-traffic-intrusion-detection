# FlowGuard — Intelligent Network Traffic Profiling & Anomaly Detection

FlowGuard is an unsupervised machine learning project that profiles network traffic behavior, discovers natural flow regimes, scores statistical anomalies without attack labels during training, and retrieves similar flows on the **CICIDS-2017** dataset (`2,096,808` cleaned flows). It pairs a single reusable Scikit-learn pipeline with an interactive 8-page Streamlit dashboard.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset Overview](#dataset-overview)
- [Feature Engineering (21 Behavioral Features)](#feature-engineering-21-behavioral-features)
- [Methodology & Pipeline Architecture](#methodology--pipeline-architecture)
- [Evaluation Results](#evaluation-results)
- [Cluster Profiles & Attack Capture (`K = 4`)](#cluster-profiles--attack-capture-k--4)
- [Project Structure](#project-structure)
- [Installation & Requirements](#installation--requirements)
- [How to Run](#how-to-run)
- [Dashboard Pages](#dashboard-pages)
- [Limitations & Future Work](#limitations--future-work)

---

## Problem Statement

Security Operations Centers (SOCs) process millions of network flow records where ground-truth attack labels are generally unavailable in real time. Signature-only detection struggles when traffic mixes shift or when probes and volumetric attacks lack known signatures. FlowGuard uses a **leak-free, unsupervised workflow** that:

1. Segments flows into interpretable behavioral profiles without using labels, IP addresses, timestamps, or raw port numbers during training.
2. Flags statistical outliers using Isolation Forest as an analyst triage signal.
3. Retrieves top-K similar flows in PCA space to speed up incident investigation.
4. Exposes EDA distributions, day-wise traffic patterns, cluster compositions, anomaly scores, and similarity search inside a Streamlit dashboard.

---

## Dataset Overview

- **Source:** CICIDS-2017 combined cleaned flow dataset (`CICIDS_2017_combined_cleaned.parquet`).
- **Dimensions:** `2,096,808` rows × `91` columns in the cleaned parquet; split into:
  - **Model Feature Matrix (`CICIDS_2017_combined_FE.csv`):** `(2,096,808, 21)`
  - **Metadata Matrix (`CICIDS_2017_combined_metadata.csv`):** `(2,096,808, 8)` — aligned row-for-row with the feature matrix (`assert len(df) == len(metadata)`).
- **Ground-Truth Labels (Evaluation Only):** `27` distinct `Label` values spanning `BENIGN`, confirmed attacks (`Botnet`, `DDoS`, `DoS GoldenEye`, `DoS Hulk`, `DoS Slowhttptest`, `Infiltration - Portscan`, `Portscan`, `SSH-Patator`, `Web Attack - Brute Force`, `Web Attack - SQL Injection`, `Web Attack - XSS`, etc.), and `- Attempted` variants.
- **Metadata Columns (8):** `Src IP dec`, `Src Port`, `Dst IP dec`, `Dst Port`, `Timestamp`, `Day`, `Label`, `Attempted Category`.

---

## Feature Engineering (21 Behavioral Features)

The final **FlowGuard Behavioral Feature Set** removes identifiers, timestamps, labels, near-constant fields, and redundant timing/ratio pairs, keeping **21** pure behavioral features that capture packet sizes, TCP flags, initial window sizes, deduplicated timing, idle/active cycles, backward-side volume, protocol, and coarse destination port groups:

| Group | Count | Exact Columns |
| :--- | :---: | :--- |
| **Actual Numeric** | 9 | `Packet Length Mean`, `Packet Length Std`, `Packet Length Min`, `SYN Flag Count`, `PSH Flag Count`, `RST Flag Count`, `FIN Flag Count`, `FWD Init Win Bytes`, `Bwd Init Win Bytes` |
| **Engineered Log Numeric** (`signed_log`, NaN filled with `0`) | 10 | `Log_Total Fwd Packet`, `Log_Total Bwd packets`, `Log_Total Length of Fwd Packet`, `Log_Total Length of Bwd Packet`, `Log_Flow Duration`, `Log_Flow Bytes/s`, `Log_Flow IAT Mean`, `Log_Flow IAT Std`, `Log_Active Mean`, `Log_Idle Mean` |
| **Categorical** | 2 | `Protocol`, `PortGroup` |

**`PortGroup` Mapping (derived from `Dst Port`):**
- `PORT_DNS`: port `53`
- `PORT_FTP`: ports `20`, `21`
- `PORT_SSH`: port `22`
- `PORT_WEB`: ports `80`, `443`, `8080`, `8443`
- `PORT_OTHER`: all other or missing ports

Feature definitions are persisted to `models/feature_cols.joblib`, and the exact column order is saved to `artifacts/feature_order.json`.

---

## Methodology & Pipeline Architecture

```text
21 Behavioral Features (9 actual + 10 Log_* + Protocol + PortGroup)
    │
    ▼
3-Branch ColumnTransformer (remainder="drop")  ──►  28 scaled features (float32)
    ├── actual_num (9):  replace_inf_with_nan → Median Impute → signed_log → RobustScaler
    ├── eng_num (10):    replace_inf_with_nan → Median Impute → RobustScaler  (no double log)
    └── cat (2):         Most-Frequent Impute → OneHotEncoder(handle_unknown="ignore")
    │
    ▼
PCA(n_components=4, random_state=42)  ──►  97.9% explained variance
    │
    ├──► KMeans(n_clusters=4, random_state=42, n_init=10)        [Traffic Profiling — full 2.1M fit]
    ├──► AgglomerativeClustering(n_clusters=4, linkage="ward")   [Cross-validation — 5k PCA sample]
    ├──► IsolationForest(n_estimators=200, contamination=0.05)   [Anomaly Detection — 200k fit, full score]
    ├──► LocalOutlierFactor(n_neighbors=20, novelty=True)        [Benchmark only — 20k fit, 50k eval]
    └──► NearestNeighbors(n_neighbors=10, metric="euclidean")    [Similarity Index — 100k PCA sample]
```

- **Scaling Diagnostics (`28` transformed features, `float32`):** absolute feature maxima have mean `4.18`, std `5.20`, min `0.59`, median `1.51`, 75th percentile `4.57`, and max `18.60`.
- **No double-logging:** Pre-logged `Log_*` features bypass `signed_log` inside the `ColumnTransformer`.
- **Shared inference pipeline:** `artifacts/final_pipeline.joblib` is loaded directly by Streamlit so dashboard scoring uses the exact fitted preprocessor, `float32` cast, `PCA(4)`, and `KMeans(4)`.
- **Anomaly score convention:** `AnomalyScore = -IsolationForest.decision_function(Z)` with explicit decision threshold `0.0` stored in `artifacts/anomaly_threshold.json`.

---

## Evaluation Results

### K-Sweep Across `K = 2..15` (`100,000`-row PCA sample; `20,000`-row silhouette sample)

| K | Silhouette | Davies-Bouldin | Calinski-Harabasz | Inertia |
| :---: | :---: | :---: | :---: | :---: |
| 2 | 0.8407 | 0.2580 | 835,335 | 860,358 |
| 3 | 0.6796 | 0.4426 | 672,817 | 556,651 |
| **4 (Selected)** | **0.8352** | **0.2179** | **839,343** | **307,370** |
| 5 | 0.7735 | 0.5686 | 1,002,909 | 195,712 |
| 6 | 0.7731 | 0.5791 | 1,048,245 | 150,656 |
| 7 | 0.7682 | 0.5272 | 1,039,893 | 126,934 |
| 8 | 0.7385 | 0.6306 | 1,082,999 | 104,762 |
| 9 | 0.7006 | 0.7052 | 1,049,373 | 94,724 |
| 10 | 0.6961 | 0.7375 | 1,035,300 | 85,446 |
| 11 | 0.6989 | 0.7067 | 1,030,674 | 77,323 |
| 12 | 0.7011 | 0.7514 | 1,022,581 | 70,907 |
| 13 | 0.7075 | 0.7375 | 1,003,269 | 66,285 |
| 14 | 0.4846 | 0.8417 | 1,005,052 | 61,119 |
| 15 | 0.6852 | 0.7419 | 976,117 | 58,452 |

`K = 4` achieves the **lowest Davies-Bouldin index (`0.2179`) across the entire sweep**, sits just `0.0056` behind `K = 2` in Silhouette while capturing 4 distinct behavioral regimes instead of collapsing into only two protocol buckets, and cuts inertia by `64%` relative to `K = 2`.

### Final Model Validation (`2,096,808` flows, `PCA = 4` at `97.9%` variance)

| Task | Model / Metric | Value | Evaluation Scope |
| :--- | :--- | :---: | :--- |
| **Clustering** | K-Means Silhouette (`k = 4`) | **0.8366** | 20,000-row PCA sample (full-fit pipeline) |
| **Clustering** | Ward Hierarchical Silhouette (`k = 4`) | **0.8347** | 5,000-row PCA sample |
| **Clustering** | Davies-Bouldin Index | **0.2143** | 20,000-row PCA sample (full-fit pipeline) |
| **Label Alignment** | Binary ARI (`Is_Attack`) | **0.2902** | Full dataset (`2,096,808` rows) |
| **Label Alignment** | Multi-class NMI (`Label`) | **0.4336** | Full dataset (`2,096,808` rows) |
| **Anomaly Detection** | Isolation Forest ROC-AUC (Deployed) | **0.6526** | 200 trees; 200k PCA fit, full-dataset score |
| **Anomaly Detection** | Local Outlier Factor ROC-AUC (Benchmark) | **0.4380** | 20 neighbors (`novelty=True`); 20k fit, 50k eval |

*K-Means (`0.8366`) and Ward Hierarchical (`0.8347`) agree within `0.0019`, indicating that the 4 clusters reflect stable structure in the PCA space rather than an artifact of K-Means initialization. Isolation Forest (`0.6526`) substantially outperforms LOF (`0.4380`) on this dataset, which is why Isolation Forest is deployed as the triage scorer.*

---

## Cluster Profiles & Attack Capture (`K = 4`)

| Cluster | Profile Name | Flow Count | Share (%) | Attack Rate (%) | Top Label | Dominant Protocol |
| :---: | :--- | :---: | :---: | :---: | :--- | :---: |
| **0** | High-Throughput Active TCP & DoS Floods | 415,622 | 19.82% | 49.08% | `BENIGN` | TCP (`6`) |
| **1** | Long-Lived / Idle-Heavy TCP & Slow-DoS | 467,082 | 22.28% | 16.46% | `BENIGN` | TCP (`6`) |
| **2** | Pure Benign Baseline (UDP / Steady Flows) | 957,657 | 45.67% | 0.07% | `BENIGN` | UDP (`17`) |
| **3** | High-Risk Portscan & Failed Probes | 256,447 | 12.23% | 90.76% | `Portscan` | TCP (`6`) |

*Total: `2,096,808` flows (`100.00%`).*

### Key Behavioral Signatures (Cluster Medians)

| Cluster | `Log_Flow Duration` | `Log_Flow Bytes/s` | `Log_Flow IAT Mean` | `Log_Idle Mean` | `Log_Active Mean` | `Packet Length Mean` | `FWD Init Win Bytes` | `PSH` / `SYN` Flags |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 12.66 | 9.70 | 9.71 | 0.00 | 0.00 | 703.18 | 29,200 | 2 / 2 |
| **1** | 17.71 | 4.56 | 14.26 | 16.12 | 11.83 | 189.10 | 8,192 | 4 / 2 |
| **2** | 10.32 | 9.13 | 9.24 | 0.00 | 0.00 | 72.00 | 0 | 0 / 0 |
| **3** | 3.91 | 0.00 | 3.85 | 0.00 | 0.00 | 0.00 | 1,024 | 0 / 1 |

### Notable Attack Capture (Column-Normalized % of Each Label per Cluster)

- **Cluster 0 (Active High-Volume TCP):** `BENIGN` (`50.92%` of cluster) mixed with `DoS Hulk` (`37.27%`) and `DDoS` (`9.63%`). Captures **`100.0%`** of `Botnet`, **`100.0%`** of `Web Attack - Brute Force`, **`100.0%`** of `Web Attack - XSS`, **`99.93%`** of `SSH-Patator`, **`97.76%`** of `DoS Hulk`, **`60.0%`** of `Web Attack - SQL Injection - Attempted`, and **`42.09%`** of `DDoS`.
- **Cluster 1 (Long-Lived / Idle-Heavy TCP):** `83.54%` `BENIGN` and `11.79%` `DDoS`, with strong concentration of slow/idle-cycle attacks. Captures **`100.0%`** of `Web Attack - SQL Injection`, **`98.93%`** of `Web Attack - XSS - Attempted`, **`98.76%`** of `Web Attack - Brute Force - Attempted`, **`96.72%`** of `DoS GoldenEye`, **`96.15%`** of `DoS Slowhttptest`, **`82.99%`** of `DoS Slowhttptest - Attempted`, **`73.32%`** of `DoS Hulk - Attempted`, and **`57.89%`** of `DDoS`.
- **Cluster 2 (Pure Benign Baseline):** **`99.93%`** `BENIGN` (`0.07%` attack rate), holding **`60.47%`** of all benign traffic in the dataset — effectively isolating steady UDP/baseline traffic for low-noise triage.
- **Cluster 3 (Portscan & Failed Probes):** **`90.76%`** attack traffic (`61.97%` `Portscan`, `26.28%` `Infiltration - Portscan`, `1.52%` `Botnet - Attempted`). Captures **`100.0%`** of `SSH-Patator - Attempted`, **`99.91%`** of `Portscan`, **`98.22%`** of `Infiltration - Portscan`, **`97.5%`** of `DoS GoldenEye - Attempted`, **`96.04%`** of `Botnet - Attempted`, and **`26.33%`** of `DoS Hulk - Attempted`.

---

## Project Structure

```text
networktraffic/
├── data/
│   ├── CICIDS_2017_combined_cleaned.parquet   # Cleaned dataset (2,096,808 × 91)
│   ├── CICIDS_2017_combined_FE.csv            # 21 behavioral features (2,096,808 × 21)
│   └── CICIDS_2017_combined_metadata.csv      # 8 metadata columns incl. Day & Label
├── models/
│   └── feature_cols.joblib                    # Saved feature group dictionary
├── notebooks/
│   ├── feature_engg_2.ipynb                   # PortGroup, signed_log engineering & CSV export
│   ├── Model_Building_Final.ipynb             # Preprocessing, PCA(4), K-sweep, clustering, anomaly & export
│   ├── flowguard_utils.py                     # Shared helpers (signed_log, replace_inf_with_nan, to_float32)
│   ├── fg.py                                  # Model loading, scoring, similarity & shared UI helpers
│   ├── app.py                                 # Streamlit entrypoint & navigation
│   ├── views/
│   │   ├── about.py                           # Project overview, metrics & Tech Stack page
│   │   └── ...                                # Overview, Data Overview, EDA, Clustering, Anomaly, Similarity, Dashboard
│   └── artifacts/
│       ├── final_pipeline.joblib              # ColumnTransformer → float32 → PCA(4) → KMeans(4)
│       ├── pca.joblib                         # Fitted PCA(4) transformer
│       ├── iso_forest.joblib                  # Isolation Forest (200 trees)
│       ├── nn_model.joblib                    # 10-NN Euclidean reference index (100k sample)
│       ├── feature_order.json                 # Exact 21 model column order
│       ├── cluster_names_corrected.json       # Cluster ID (0–3) → descriptive profile name
│       ├── anomaly_threshold.json             # Explicit Isolation Forest threshold (0.0)
│       └── model_metrics.json                 # Saved evaluation metrics
└── README.md
```

---

## Installation & Requirements

- **Python:** Tested on Python **`3.14.6`** inside the `networktraffic` virtual environment.
- **Core Packages:**

```bash
pip install numpy pandas pyarrow scikit-learn scipy joblib matplotlib seaborn plotly streamlit
```

---

## How to Run

### 1. Reproduce Feature Engineering & Model Training

1. Run **`notebooks/feature_engg_2.ipynb`** end-to-end to create:
   - `data/CICIDS_2017_combined_FE.csv` `(2,096,808, 21)`
   - `data/CICIDS_2017_combined_metadata.csv` `(2,096,808, 8)`
   - `models/feature_cols.joblib`
2. Run **`notebooks/Model_Building_Final.ipynb`** end-to-end (`FINAL_K = 4`) to train the pipeline, evaluate K-Means (`k = 2..15`), Ward Hierarchical, Isolation Forest, LOF benchmark, and 10-NN index, and export all artifacts into `notebooks/artifacts/`.

### 2. Launch the Interactive Streamlit Dashboard

```cmd
cd /d D:\Aswini\EDA\networktraffic\notebooks
D:\Aswini\EDA\networktraffic\Scripts\streamlit.exe run app.py
```

In the sidebar:
- Choose **Local files (full dataset)** to score `CICIDS_2017_combined_FE.csv` + `CICIDS_2017_combined_metadata.csv` (defaults to a fast `100,000`-row random sample, adjustable up to `2,100,000`).
- Or choose **Upload CSV** / **Synthetic demo** to explore without local dataset paths.

---

## Dashboard Pages

1. **Overview** — High-level dataset summary, KPIs, and pipeline status.
2. **Data Overview** — Schema inspection, sample records, and metadata preview.
3. **Exploratory Data Analysis** — Feature distributions, correlations, protocol/port splits, and day-wise patterns (`Day` column).
4. **Clustering** — K-Means (`K = 4`) distribution, median behavioral profiles, label composition heatmap, and Ward comparison.
5. **Anomaly Detection** — Isolation Forest score distributions, adjustable threshold triage (default `0.0`), and LOF benchmark comparison.
6. **Similarity Search** — Top-K nearest-neighbor flow retrieval (Euclidean & cosine) in PCA space.
7. **Dashboard** — Combined visual triage across clusters, anomaly flags, and sequence/day patterns.
8. **About FlowGuard** — Project objectives, key highlights, pipeline specs, and tech stack.

---

## Limitations & Future Work

- **Behavioral clusters ≠ exact attack labels:** Unsupervised clusters group similar flow mechanics. Clusters 0 (`49.08%` attack) and 1 (`16.46%` attack) mix legitimate TCP flows with DoS/brute-force/web attacks, so cluster assignment should be paired with anomaly scoring and analyst context.
- **Dense attacks reduce pure outlier ROC-AUC:** Because Isolation Forest isolates statistically rare flows, volumetric floods (`DoS Hulk`, `DDoS`) and repetitive `Portscan` traffic form dense regions rather than isolated tails — explaining the moderate global ROC-AUC (`0.6526`) despite strong cluster concentration (`90.76%` attack in Cluster 3).
- **Row sequence vs. continuous streaming windows:** File-order plots represent capture sequence rather than real-time sliding windows.
- **Future enhancements:** Add time-windowed flow aggregation, drift monitoring across capture days, per-flow SHAP explanations for anomaly scores, and semi-supervised fine-tuning once SOC analyst feedback labels become available.
