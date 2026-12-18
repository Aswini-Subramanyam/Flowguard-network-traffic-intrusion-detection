"""FlowGuard helpers: model scoring (core), shared UI widgets (ui) and data loading (state).

Pages in views/ do `import fg` and call fg.<name>.
"""
from __future__ import annotations

import base64
import hashlib
import inspect
import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from flowguard_utils import replace_inf_with_nan, signed_log

# ======================================================================
# MODEL / DATA LOGIC
# ======================================================================

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
DATA = ROOT / "data"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROTOCOL_ID_MAP = {
    0: "HOPOPT",
    1: "ICMP",
    6: "TCP",
    17: "UDP",
}
PROTOCOL_MAP = {
    "Protocol_0": "HOPOPT",
    "Protocol_1": "ICMP",
    "Protocol_6": "TCP",
    "Protocol_17": "UDP",
}
PORT_MAP = {
    "PORT_DNS": "DNS",
    "PORT_FTP": "FTP",
    "PORT_OTHER": "Other",
    "PORT_SSH": "SSH",
    "PORT_WEB": "Web",
}
ONEHOT = list(PROTOCOL_MAP) + list(PORT_MAP)
META_CANDIDATES = [
    "Label",
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Src IP dec",
    "Dst IP dec",
    "Src Port",
    "Dst Port",
    "Timestamp",
    "Day",
    "Attempted Category",
]

ACTUAL_NUM_FEATURES = [
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Min",
    "SYN Flag Count",
    "PSH Flag Count",
    "RST Flag Count",
    "FIN Flag Count",
    "FWD Init Win Bytes",
    "Bwd Init Win Bytes",
]
ENGINEERED_NUM_FEATURES = [
    "Log_Total Fwd Packet",
    "Log_Total Bwd packets",
    "Log_Total Length of Fwd Packet",
    "Log_Total Length of Bwd Packet",
    "Log_Flow Duration",
    "Log_Flow Bytes/s",
    "Log_Flow IAT Mean",
    "Log_Flow IAT Std",
    "Log_Active Mean",
    "Log_Idle Mean",
]
CAT_FEATURES = ["Protocol", "PortGroup"]
DEFAULT_FEATURES = ACTUAL_NUM_FEATURES + ENGINEERED_NUM_FEATURES + CAT_FEATURES

# Verified K = 4 outputs from Model_Building_Final.ipynb (2,096,808 flows, PCA=4 @ 97.9% variance)
NOTEBOOK_CLUSTER_SIZES = [415622, 467082, 957657, 256447]
NOTEBOOK_PCA_EXPLAINED_VAR_PCT = 97.9
DEFAULT_CLUSTER_NAMES = {
    0: "High-Throughput Active TCP & DoS Floods",
    1: "Long-Lived / Idle-Heavy TCP & Slow-DoS",
    2: "Pure Benign Baseline (UDP / Steady Flows)",
    3: "High-Risk Portscan & Failed Probes",
}


def build_nb_tables(metrics: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build verified clustering & anomaly benchmark tables from model_metrics.json (or notebook defaults)."""
    m = metrics or {}
    k = int(m.get("k", 4))
    sil = float(m.get("silhouette_20k", 0.8366))
    hc_sil = float(m.get("hierarchical_silhouette_5k", 0.8347))
    db = float(m.get("davies_bouldin_20k", 0.2143))
    ari = float(m.get("binary_ari", 0.2902))
    nmi = float(m.get("multiclass_nmi", 0.4336))
    iso_auc = float(m.get("iso_forest_roc_auc", 0.6526))
    lof_auc = float(m.get("lof_roc_auc_50k", 0.4380))

    cl_rows = [
        {
            "Algorithm": "KMeans",
            "Clusters": k,
            "Silhouette": sil,
            "Notes": f"Selected (k={k}): DB {db:.4f}, ARI {ari:.4f}, NMI {nmi:.4f}",
        },
        {
            "Algorithm": "Hierarchical (Ward)",
            "Clusters": k,
            "Silhouette": hc_sil,
            "Notes": "5,000-row PCA sample; Ward linkage",
        },
    ]
    if "dbscan_silhouette" in m:
        cl_rows.append(
            {
                "Algorithm": "DBSCAN",
                "Clusters": int(m.get("dbscan_clusters", 0)),
                "Silhouette": float(m["dbscan_silhouette"]),
                "Notes": m.get("dbscan_notes", "PCA sample benchmark"),
            }
        )

    nb_cl = pd.DataFrame(cl_rows)
    nb_an = pd.DataFrame({
        "Algorithm": ["Isolation Forest", "Local Outlier Factor"],
        "ROC-AUC": [iso_auc, lof_auc],
        "Notes": [
            "Deployed (200 trees, fit on 200k PCA flows, scored on 2.1M)",
            f"Not deployed; 20k fit / 50k eval ROC-AUC = {lof_auc:.4f}",
        ],
    })
    return nb_cl, nb_an


NB_CLUSTERING, NB_ANOMALY = build_nb_tables()


@dataclass
class Artifacts:
    pipeline: object
    iso: object
    features: list
    names: dict
    threshold: float | None
    names_source: str
    nn_model: object | None = None
    nn_reference_metadata: pd.DataFrame | None = None
    cluster_summary_raw: dict | None = None
    metrics: dict | None = None

    @property
    def n_clusters(self) -> int:
        if "kmeans" in getattr(self.pipeline, "named_steps", {}):
            return int(self.pipeline.named_steps["kmeans"].n_clusters)
        return 4

    @property
    def n_components(self) -> int:
        if "pca" in getattr(self.pipeline, "named_steps", {}):
            return int(self.pipeline.named_steps["pca"].n_components_)
        return 4

    @property
    def explained_variance_pct(self) -> float:
        if self.metrics and "pca_explained_variance_pct" in self.metrics:
            return float(self.metrics["pca_explained_variance_pct"])
        if "pca" in getattr(self.pipeline, "named_steps", {}):
            return round(float(self.pipeline.named_steps["pca"].explained_variance_ratio_.sum() * 100.0), 2)
        return NOTEBOOK_PCA_EXPLAINED_VAR_PCT


def _resolve_artifact_file(art_dir: Path, candidates: list[str]) -> Path | None:
    for name in candidates:
        p = art_dir / name
        if p.exists():
            return p
    return None


@st.cache_resource(show_spinner="Loading model artifacts…")
def load_artifacts(art_dir: Path = ART) -> Artifacts:
    import flowguard_utils  # noqa: F401

    feat_path = _resolve_artifact_file(art_dir, ["feature_order.json"])
    features = (
        json.loads(feat_path.read_text(encoding="utf-8"))
        if feat_path is not None
        else list(DEFAULT_FEATURES)
    )

    pipe_path = _resolve_artifact_file(art_dir, ["final_pipeline.joblib", "pipeline.joblib"])
    pipeline = joblib.load(pipe_path) if pipe_path is not None else None

    iso_path = _resolve_artifact_file(art_dir, ["iso_forest.joblib", "isolation_forest.joblib"])
    iso = joblib.load(iso_path) if iso_path is not None else None

    nn_path = _resolve_artifact_file(art_dir, ["nn_model.joblib"])
    nn_model = joblib.load(nn_path) if nn_path is not None else None

    nn_meta_path = _resolve_artifact_file(art_dir, ["nn_reference_metadata.parquet"])
    nn_ref_meta = pd.read_parquet(nn_meta_path) if nn_meta_path is not None else None

    thr_path = _resolve_artifact_file(art_dir, ["anomaly_threshold.json"])
    if thr_path is not None:
        raw_thr = json.loads(thr_path.read_text(encoding="utf-8")).get("threshold", None)
        threshold = float(raw_thr) if raw_thr is not None else None
    else:
        threshold = None

    summary_json = _resolve_artifact_file(art_dir, ["cluster_summary.json"])
    summary_data = (
        json.loads(summary_json.read_text(encoding="utf-8"))
        if summary_json is not None
        else None
    )

    metrics_json = _resolve_artifact_file(art_dir, ["model_metrics.json"])
    metrics_data = (
        json.loads(metrics_json.read_text(encoding="utf-8"))
        if metrics_json is not None
        else None
    )

    names = dict(DEFAULT_CLUSTER_NAMES)
    names_source = "built-in defaults"
    corrected = _resolve_artifact_file(art_dir, ["cluster_names_corrected.json", "cluster_names.json"])
    if corrected is not None:
        loaded_names = json.loads(corrected.read_text(encoding="utf-8"))
        names = {int(k): v for k, v in loaded_names.items()}
        names_source = corrected.name
    elif isinstance(summary_data, dict):
        names = {}
        for k, v in summary_data.items():
            if isinstance(v, dict) and v.get("profile_name"):
                names[int(k)] = v["profile_name"]
        names_source = "cluster_summary.json"

    global NB_CLUSTERING, NB_ANOMALY
    NB_CLUSTERING, NB_ANOMALY = build_nb_tables(metrics_data)

    return Artifacts(
        pipeline=pipeline,
        iso=iso,
        features=features,
        names=names,
        threshold=threshold,
        names_source=names_source,
        nn_model=nn_model,
        nn_reference_metadata=nn_ref_meta,
        cluster_summary_raw=summary_data,
        metrics=metrics_data,
    )


@dataclass
class Dataset:
    df: pd.DataFrame
    Z: np.ndarray
    art: Artifacts
    source: str
    n_source_rows: int
    total_rows: int = 0

    @property
    def n_total(self) -> int:
        return max(self.total_rows, self.n_source_rows, len(self.df))

    @property
    def has_label(self) -> bool:
        return "Label" in self.df.columns


def find_sample() -> Path | None:
    for name in ("flowguard_sample.parquet", "flowguard_sample.csv"):
        p = DATA / name
        if p.exists():
            return p
    return None


def load_dataset_info() -> dict:
    p = DATA / "dataset_info.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def records_help(ctx) -> str:
    if ctx.n_total > len(ctx.df):
        return (
            f"Full dataset. Charts and percentages are computed on a random sample of "
            f"{len(ctx.df):,} flows."
        )
    return "All loaded flows are analysed."


DEFAULT_CLEANED = r"D:\Aswini\EDA\networktraffic\data\CICIDS_2017_combined_FE.csv"
DEFAULT_META = r"D:\Aswini\EDA\networktraffic\data\CICIDS_2017_combined_metadata.csv"


def _derive_port_group_series(df: pd.DataFrame) -> pd.Series:
    if "PortGroup" in df.columns:
        vals = df["PortGroup"].astype(str)
        return vals.where(vals.str.startswith("PORT_"), "PORT_" + vals.str.upper())
    present = [c for c in PORT_MAP if c in df.columns]
    if present:
        return pd.Series(
            np.select(
                [df[c].to_numpy() == 1 for c in present],
                present,
                default="PORT_OTHER",
            ),
            index=df.index,
        )
    port_col = next((c for c in ("Dst Port", "Dst_Port", "Destination Port") if c in df.columns), None)
    if port_col is None:
        return pd.Series("PORT_OTHER", index=df.index)
    ports = pd.to_numeric(df[port_col], errors="coerce").fillna(-1).astype(int)
    return pd.Series(
        np.select(
            [
                ports == 53,
                ports.isin([20, 21]),
                ports == 22,
                ports.isin([80, 443, 8080, 8443]),
            ],
            ["PORT_DNS", "PORT_FTP", "PORT_SSH", "PORT_WEB"],
            default="PORT_OTHER",
        ),
        index=df.index,
    )


def ensure_model_columns(raw: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Derive PortGroup and Log_* columns if raw columns are provided instead of pre-logged CSV."""
    df = raw.copy()
    if "PortGroup" in features and "PortGroup" not in df.columns:
        df["PortGroup"] = _derive_port_group_series(df)

    for col in features:
        if col.startswith("Log_") and col not in df.columns:
            src = col[4:]
            if src in df.columns:
                vals = pd.to_numeric(df[src], errors="coerce").to_numpy(dtype=np.float64)
                vals = replace_inf_with_nan(vals)
                df[col] = signed_log(np.nan_to_num(vals, nan=0.0))
    return df


def read_local(data_path: str, meta_path: str, features: list[str]) -> pd.DataFrame:
    """Read cleaned parquet or feature CSV (+ optional metadata) without blowing up RAM."""
    p = Path(data_path)
    if p.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        avail = set(pq.read_schema(p).names)
        raw_sources = {f[4:] for f in features if f.startswith("Log_")}
        keep = [
            c
            for c in avail
            if c in set(features) or c in raw_sources or c in set(META_CANDIDATES)
        ]
        X = pd.read_parquet(p, columns=keep)
    else:
        raw_sources = {f[4:] for f in features if f.startswith("Log_")}
        keep_set = set(features) | raw_sources | set(META_CANDIDATES)
        X = pd.read_csv(p, usecols=lambda c: c in keep_set)

    if meta_path:
        head = pd.read_csv(meta_path, nrows=0).columns
        cols = [c for c in META_CANDIDATES if c in head and c not in X.columns]
        if cols:
            M = pd.read_csv(meta_path, usecols=cols)
            if len(M) != len(X):
                raise ValueError(
                    f"data file has {len(X):,} rows but metadata has {len(M):,} — they must match"
                )
            X = pd.concat([M, X], axis=1)
    return X


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def _format_protocol_column(df: pd.DataFrame) -> pd.Series:
    if "Protocol" in df.columns:
        s_num = pd.to_numeric(df["Protocol"], errors="coerce")
        mapped = s_num.map(PROTOCOL_ID_MAP)
        return mapped.fillna(df["Protocol"].astype(str))
    present = [c for c in PROTOCOL_MAP if c in df.columns]
    if present:
        return pd.Series(
            np.select(
                [df[c].to_numpy() == 1 for c in present],
                [PROTOCOL_MAP[c] for c in present],
                default="Other",
            ),
            index=df.index,
        )
    return pd.Series("Other", index=df.index)


def _format_port_group_display(raw: pd.DataFrame) -> pd.Series:
    pg = _derive_port_group_series(raw)
    return pg.map(PORT_MAP).fillna(pg.str.replace("PORT_", "", regex=False))


def score_frame(raw: pd.DataFrame, art: Artifacts):
    X = pd.DataFrame(index=raw.index)
    for col in art.features:
        if col == "PortGroup":
            X[col] = _derive_port_group_series(raw).astype(str)
        elif col == "Protocol":
            X[col] = pd.to_numeric(raw[col], errors="coerce")
        else:
            X[col] = (
                pd.to_numeric(raw[col], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .astype(np.float64)
            )

    if art.pipeline is not None:
        Z = art.pipeline[:-1].transform(X)
        Z = np.asarray(Z, dtype=np.float32)
        if "kmeans" in getattr(art.pipeline, "named_steps", {}):
            clusters = art.pipeline.named_steps["kmeans"].predict(Z)
        else:
            clusters = art.pipeline.predict(X)
    else:
        num_cols = [c for c in art.features if c not in ("Protocol", "PortGroup")]
        Z = np.nan_to_num(X[num_cols].to_numpy(dtype=np.float32), nan=0.0)
        clusters = np.zeros(len(X), dtype=int)

    if art.iso is not None:
        if hasattr(art.iso, "decision_function"):
            scores = -art.iso.decision_function(Z)
        else:
            scores = -art.iso.score_samples(Z)
    else:
        scores = np.linalg.norm(Z, axis=1)

    return X, Z.astype(np.float32), np.asarray(clusters, dtype=int), np.asarray(scores, dtype=np.float64)


def make_dataset(
    raw: pd.DataFrame,
    art: Artifacts,
    max_rows=None,
    seed=42,
    source="upload",
    total_rows=0,
) -> Dataset:
    n_source = len(raw)
    if max_rows and n_source > max_rows:
        raw = raw.sample(max_rows, random_state=seed).sort_index()

    raw = ensure_model_columns(raw, art.features)
    missing = [c for c in art.features if c not in raw.columns]
    if missing:
        raise ValueError(f"{len(missing)} required feature column(s) missing, e.g. {missing[:6]}")

    orig_pos = raw.index.to_numpy()
    raw = raw.reset_index(drop=True)
    X, Z, clusters, scores = score_frame(raw, art)

    meta_cols = [c for c in META_CANDIDATES if c in raw.columns]
    df = pd.concat([raw[meta_cols], X], axis=1)
    if "Flow ID" not in df.columns:
        df.insert(0, "Flow ID", orig_pos.astype(str))
    df["Seq"] = orig_pos / max(n_source - 1, 1)

    df["Protocol"] = _format_protocol_column(df)
    df["PortGroup"] = _format_port_group_display(raw)

    # Preserve linear volume/timing columns when present, or invert Log_* cleanly
    linear_fallbacks = {
        "Flow Duration": "Log_Flow Duration",
        "Flow Bytes/s": "Log_Flow Bytes/s",
        "Total Fwd Packet": "Log_Total Fwd Packet",
        "Total Bwd packets": "Log_Total Bwd packets",
    }
    for lin_col, log_col in linear_fallbacks.items():
        if lin_col in raw.columns:
            df[lin_col] = pd.to_numeric(raw[lin_col], errors="coerce")
        elif log_col in df.columns:
            inv = np.expm1(np.clip(np.abs(df[log_col].to_numpy()), 0, 50))
            df[lin_col] = np.round(inv) if "Packet" in lin_col or "packets" in lin_col else inv

    df["Cluster"] = clusters.astype(int)
    df["ClusterName"] = df["Cluster"].map(art.names).fillna("Unnamed")
    df["ClusterLabel"] = df["Cluster"].astype(str) + " · " + df["ClusterName"]
    df["AnomalyScore"] = scores

    if "Label" in df.columns:
        df["Label"] = df["Label"].astype(str)
        df["IsAttack"] = df["Label"].str.upper().ne("BENIGN")
        df["LabelFamily"] = df["Label"].map(label_family)

    return Dataset(df, Z, art, source, n_source, total_rows)


def effective_threshold(art: Artifacts, scores: pd.Series, default_quantile: float = 0.95) -> float:
    """Return saved threshold if explicitly set (including 0.0); otherwise fallback quantile."""
    if art.threshold is not None and np.isfinite(art.threshold):
        return float(art.threshold)
    return float(scores.quantile(default_quantile))


def label_family(label: str) -> str:
    u = str(label).upper()
    if u == "BENIGN":
        return "BENIGN"
    if "DDOS" in u:
        return "DDoS"
    if "DOS" in u:
        return "DoS"
    if "WEB ATTACK" in u:
        return "Web Attack"
    if "INFILTRATION" in u:
        return "Infiltration"
    if "PORTSCAN" in u:
        return "PortScan"
    if "BOTNET" in u:
        return "Bot"
    if "PATATOR" in u or "BRUTE" in u:
        return "Brute Force"
    if "HEARTBLEED" in u:
        return "Heartbleed"
    return "Other"


def feature_groups(features):
    g = {
        "Timing": [],
        "Volume & size": [],
        "Flags & headers": [],
        "Protocol & port": [],
    }
    for f in features:
        if f in ONEHOT or f in ("Protocol", "PortGroup"):
            g["Protocol & port"].append(f)
        elif any(k in f for k in ("Duration", "IAT", "Active", "Idle", "Flow Time")):
            g["Timing"].append(f)
        elif any(k in f for k in ("Flag", "Header", "Win", "Seg Size", "Down/Up")):
            g["Flags & headers"].append(f)
        else:
            g["Volume & size"].append(f)
    return g


def sequence_bins(df: pd.DataFrame, n_bins=40) -> pd.Series:
    return np.minimum((df["Seq"] * n_bins).astype(int), n_bins - 1)


def synthetic_demo(art: Artifacts, n=50_000, seed=7) -> pd.DataFrame:
    """Unlabelled demo flows generated around the saved KMeans centres (21 behavioral features)."""
    rng = np.random.default_rng(seed)
    n_cl = art.n_clusters
    n_comp = art.n_components
    weights = np.array(NOTEBOOK_CLUSTER_SIZES[:n_cl], dtype=float)
    if len(weights) < n_cl:
        weights = np.ones(n_cl, dtype=float)
    weights /= weights.sum()

    c = rng.choice(n_cl, size=n, p=weights)
    if art.pipeline is not None and "kmeans" in getattr(art.pipeline, "named_steps", {}):
        km = art.pipeline.named_steps["kmeans"]
        pca = art.pipeline.named_steps["pca"]
        centers = np.asarray(km.cluster_centers_, dtype=np.float64)
        spread = np.sqrt(np.maximum(pca.explained_variance_, 1e-3)) * 0.35
        Z = centers[c] + rng.normal(size=(n, centers.shape[1])) * spread
        X_inv = pca.inverse_transform(Z)
    else:
        Z = rng.normal(size=(n, n_comp)).astype(np.float32)
        X_inv = np.zeros((n, len(art.features)), dtype=np.float64)

    out = pd.DataFrame(columns=art.features)
    idx_ptr = 0
    for col in art.features:
        if col == "Protocol":
            # Cluster 2 is predominantly UDP (17); Clusters 0, 1, 3 are predominantly TCP (6)
            out[col] = np.where(c == 2, 17, 6)
        elif col == "PortGroup":
            out[col] = np.where(
                c == 2,
                rng.choice(["PORT_DNS", "PORT_OTHER"], size=n, p=[0.78, 0.22]),
                rng.choice(
                    ["PORT_WEB", "PORT_OTHER", "PORT_SSH", "PORT_FTP"],
                    size=n,
                    p=[0.60, 0.28, 0.08, 0.04],
                ),
            )
        elif col.startswith("Log_"):
            base_val = X_inv[:, min(idx_ptr, X_inv.shape[1] - 1)] if X_inv.size else rng.normal(5, 2, n)
            out[col] = np.clip(np.abs(base_val) + rng.uniform(0.5, 4.0, n), 0.0, 18.0)
            idx_ptr += 1
        elif "Win Bytes" in col:
            out[col] = np.where(
                c == 2,
                0.0,
                rng.choice([0.0, 1024.0, 8192.0, 29200.0], size=n, p=[0.15, 0.30, 0.25, 0.30]),
            )
            idx_ptr += 1
        elif "Flag Count" in col:
            out[col] = np.where(c == 2, 0.0, rng.choice([0.0, 1.0, 2.0, 4.0], size=n, p=[0.35, 0.25, 0.25, 0.15]))
            idx_ptr += 1
        else:
            out[col] = np.round(np.clip(rng.normal(220.0, 140.0, size=n), 0.0, 1500.0), 2)
            idx_ptr += 1

    return out


def euclidean_topk(
    Z: np.ndarray,
    qi: int,
    k: int,
    mask: np.ndarray | None = None,
    nn_model: object | None = None,
    use_nn_index: bool = False,
):
    """Top-K nearest neighbors by Euclidean distance in PCA space.

    Only uses the pre-fitted `nn_model` when `use_nn_index=True` and `Z` matches its exact fit array
    so returned indices stay aligned with the active DataFrame.
    """
    if (
        use_nn_index
        and nn_model is not None
        and hasattr(nn_model, "kneighbors")
        and mask is None
        and getattr(nn_model, "n_samples_fit_", None) == len(Z)
    ):
        q_vec = Z[qi : qi + 1]
        n_req = min(k + 1, len(Z))
        dists, nbr_idx = nn_model.kneighbors(q_vec, n_neighbors=n_req)
        dists, nbr_idx = dists[0], nbr_idx[0]
        keep = nbr_idx != qi
        return nbr_idx[keep][:k], dists[keep][:k]

    dists_all = np.linalg.norm(Z - Z[qi], axis=1)
    dists_all[qi] = np.inf
    if mask is not None:
        dists_all = np.where(mask, dists_all, np.inf)
    finite_cnt = int(np.isfinite(dists_all).sum())
    k_eff = min(k, finite_cnt)
    if k_eff <= 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    idx = np.argpartition(dists_all, k_eff - 1)[:k_eff]
    idx = idx[np.argsort(dists_all[idx])]
    return idx, dists_all[idx]


def cosine_topk(Z: np.ndarray, qi: int, k: int, mask: np.ndarray | None = None):
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    sims = Zn @ Zn[qi]
    sims[qi] = -np.inf
    if mask is not None:
        sims = np.where(mask, sims, -np.inf)
    k = min(k, int(np.isfinite(sims).sum()))
    if k <= 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return idx, sims[idx]


def cluster_summary(df: pd.DataFrame, col="Cluster") -> pd.DataFrame:
    g = df.groupby(col)
    dur_col = "Flow Duration" if "Flow Duration" in df.columns else None
    pkt_len_col = "Packet Length Mean" if "Packet Length Mean" in df.columns else None

    data = {
        "Flows": g.size(),
        "Share %": (g.size() / len(df) * 100).round(2),
    }
    if dur_col:
        data["Median duration (s)"] = (g[dur_col].median() / 1e6).round(4)
    if pkt_len_col:
        data["Median pkt length"] = g[pkt_len_col].median().round(1)

    out = pd.DataFrame(data)
    if "ClusterName" in df.columns and col == "Cluster":
        out.insert(0, "Name", g["ClusterName"].first())
    if "IsAttack" in df.columns and "Label" in df.columns:
        out["Attack rate %"] = (g["IsAttack"].mean() * 100).round(2)
        out["Dominant label"] = g["Label"].agg(lambda s: s.value_counts().index[0])
    if "AnomalyScore" in df.columns:
        out["Median anomaly score"] = g["AnomalyScore"].median().round(4)
    return out.reset_index()


# ======================================================================
# UI HELPERS
# ======================================================================

NORMAL, ANOMALY, GREEN, NAVY = "#3B6FB6", "#D64545", "#2E7D5B", "#1F3A5F"
CLUSTER_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#1b9e77",
    "#a6761d",
]
THEME_TOML = """[theme]
base = "light"
primaryColor = "#2E7D5B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F3F6FB"
textColor = "#1B2A41"

[theme.sidebar]
backgroundColor = "#0B1F3A"
secondaryBackgroundColor = "#16335C"
textColor = "#EAF1FB"
primaryColor = "#2DD4BF"

[server]
maxUploadSize = 500
"""
ACCENTS = ["#2563EB", "#16A34A", "#EA580C", "#7C3AED", "#DC2626", "#0D9488", "#DB2777", "#CA8A04"]
pio.templates["flowguard"] = go.layout.Template(
    layout=dict(
        colorway=ACCENTS,
        font=dict(color="#1B2A41"),
        title=dict(font=dict(size=16, color="#1B2A41")),
    )
)
pio.templates.default = "plotly_white+flowguard"

PAGE_STYLE = {
    "Overview": (1, "#2563EB"),
    "Data Overview": (2, "#16A34A"),
    "Exploratory Data Analysis": (3, "#EA580C"),
    "Clustering": (4, "#7C3AED"),
    "Anomaly Detection": (5, "#DC2626"),
    "Similarity Search": (6, "#0D9488"),
    "Dashboard": (7, "#DB2777"),
    "About FlowGuard": (8, "#2563EB"),
}
PLOT_CONFIG = {
    "displaylogo": False,
    "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "flowguard_chart"},
}


def _has(fn, param):
    try:
        return param in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def plot(fig, key=None, height=None):
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10))
    if height:
        fig.update_layout(height=height)
    kw = {"width": "stretch"} if _has(st.plotly_chart, "width") else {"use_container_width": True}
    st.plotly_chart(fig, config=PLOT_CONFIG, key=key, theme=None, **kw)


def table(df, height=None, **kw):
    kw2 = {"width": "stretch"} if _has(st.dataframe, "width") else {"use_container_width": True}
    if height is not None:
        kw["height"] = height
    st.dataframe(df, hide_index=True, **kw2, **kw)


def download_csv(df, name, label="Download CSV", key=None):
    st.download_button(
        label,
        df.to_csv(index=False).encode("utf-8"),
        file_name=name,
        mime="text/csv",
        key=key,
    )


def kpis(items):
    cols = st.columns(len(items))
    for col, (label, value, help_) in zip(cols, items):
        with col, st.container(border=True):
            st.metric(label, value, help=help_)


def fmt_int(n):
    return f"{int(n):,}"


def fmt_seconds(us):
    s = float(us) / 1e6
    return f"{s:,.2f} s" if s >= 1 else f"{s * 1000:,.1f} ms"


def header(title, subtitle, ctx=None):
    num, color = PAGE_STYLE.get(title, (None, NAVY))
    badge = f'<div class="fg-badge" style="background:{color}">{num}</div>' if num else ""
    st.markdown(
        "<style>:root{--fg-accent:" + color + ";}</style>"
        f'<div class="fg-head" style="border-bottom:3px solid {color}">{badge}'
        f'<div><div class="fg-title" style="color:{color}">{title}</div>'
        f'<div class="fg-subtitle">{subtitle}</div></div></div>',
        unsafe_allow_html=True,
    )
    if ctx is not None and ctx.source == "demo":
        st.warning(
            "**Synthetic demo data** — generated around the saved cluster centres, "
            "not real traffic and has no labels. Choose *Local files* in the sidebar for real results.",
            icon="🧪",
        )


def no_data():
    st.info(
        "No data loaded. Pick a **Data source** in the sidebar "
        "(Synthetic demo works instantly; or upload a feature CSV/Parquet).",
        icon="📂",
    )


def need_labels(what="This view"):
    st.info(
        f"{what} needs a `Label` column (ground truth). Load local files with metadata "
        "or upload a file that includes `Label`.",
        icon="🏷️",
    )


def cluster_colors(labels):
    labels = sorted(
        pd.unique(pd.Series(labels).astype(str)),
        key=lambda s: (int(s.split(" ")[0]) if s.split(" ")[0].lstrip("-").isdigit() else 999, s),
    )
    return {lab: CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)] for i, lab in enumerate(labels)}


def hist_fig(
    values,
    groups=None,
    nbins=60,
    xtitle="",
    color_map=None,
    barmode="stack",
    logy=False,
    title=None,
):
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v)
    if not ok.any():
        return go.Figure()
    edges = np.histogram_bin_edges(v[ok], bins=nbins)
    centers, widths = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
    fig = go.Figure()
    if groups is None:
        counts, _ = np.histogram(v[ok], bins=edges)
        fig.add_bar(x=centers, y=counts, width=widths, marker_color=NORMAL, name="Flows")
        fig.update_layout(showlegend=False)
    else:
        g = np.asarray(groups)
        for name in pd.unique(g[ok]):
            counts, _ = np.histogram(v[ok & (g == name)], bins=edges)
            fig.add_bar(
                x=centers,
                y=counts,
                width=widths,
                name=str(name),
                marker_color=(color_map or {}).get(name),
            )
    fig.update_layout(barmode=barmode, xaxis_title=xtitle, yaxis_title="Flows", title=title)
    if logy:
        fig.update_yaxes(type="log")
    return fig


def donut(labels, values, colors=None, title=None):
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.55,
            sort=False,
            marker=dict(colors=colors) if colors else None,
            textinfo="percent",
        )
    )
    fig.update_layout(title=title)
    return fig


BRAND_SVG = (
    '<svg width="46" height="52" viewBox="0 0 44 50" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M22 2 L40 9 V24 C40 36 32 44 22 48 C12 44 4 36 4 24 V9 Z" fill="#14305A" stroke="#2DD4BF" stroke-width="3"/>'
    '<rect x="15" y="21" width="14" height="11" rx="2" fill="#fff"/>'
    '<path d="M17.5 21 v-3.5 a4.5 4.5 0 0 1 9 0 V21" fill="none" stroke="#fff" stroke-width="2.4"/></svg>'
)


def brand_img(width=46):
    uri = "data:image/svg+xml;base64," + base64.b64encode(BRAND_SVG.encode()).decode()
    return f'<img src="{uri}" width="{width}" style="flex:none"/>'


def brand_sidebar():
    st.markdown(
        f'<div class="fg-brand-wrap">{brand_img(46)}<div><div class="fg-brand">Flow<span>Guard</span></div>'
        '<div class="fg-tag">Intelligent Network Traffic Profiling &amp; Anomaly Detection</div></div></div>',
        unsafe_allow_html=True,
    )


def inject_css():
    st.markdown(
        """
    <style>
      .block-container {padding-top: 4rem; max-width: 1280px;}
      :root {--fg-accent: #2563EB;}
      .fg-head {display:flex; align-items:center; gap:.9rem; padding-bottom:.6rem; margin-bottom:1rem;}
      .fg-badge {width:2.5rem; height:2.5rem; border-radius:50%; color:#fff; font-weight:700; font-size:1.2rem;
                 display:flex; align-items:center; justify-content:center; flex:none;}
      .fg-title {font-size:1.9rem; font-weight:800; line-height:1.1;}
      .fg-subtitle {font-size:.95rem; opacity:.75;}
      .fg-hero {font-size:2.6rem; font-weight:800; color:#1F3A5F; line-height:1.05; margin:.2rem 0;}
      .fg-hero span {color:#2E7D5B;}
      .fg-hero-sub {font-size:1.25rem; font-weight:700; color:#1F3A5F; margin-bottom:.6rem;}
      .block-container h3 {color:#1F3A5F; border-left:5px solid var(--fg-accent); padding-left:.6rem; margin-top:1.2rem;}
      [data-testid="stMetricLabel"] p {color: var(--fg-accent); font-weight:600;}
      [data-testid="stMetricValue"] {font-size:1.7rem; font-weight:700; color:#1F3A5F;}
      button[data-baseweb="tab"][aria-selected="true"] {color: var(--fg-accent) !important; font-weight:700;}
      div[data-baseweb="tab-highlight"] {background-color: var(--fg-accent) !important;}
      [data-testid="stSidebar"] .fg-brand-wrap {display:flex; align-items:center; gap:.7rem; margin:.4rem 0 1.1rem 0;}
      [data-testid="stSidebar"] .fg-brand {font-size:2.15rem; font-weight:800; color:#fff; line-height:1;}
      [data-testid="stSidebar"] .fg-brand span {color:#2DD4BF;}
      [data-testid="stSidebar"] .fg-tag {font-size:.72rem; color:#B9C8DD; margin-top:.25rem; line-height:1.25;}
      [data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {border-radius:.55rem; padding:.45rem .7rem;}
      [data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"]
          {background: rgba(45,212,191,.22); font-weight:700;}
    </style>""",
        unsafe_allow_html=True,
    )


# ======================================================================
# DATA SOURCE + CACHING
# ======================================================================


@st.cache_resource(show_spinner="Loading model artifacts…")
def artifacts():
    return load_artifacts()


@st.cache_resource(show_spinner="Scoring flows (pipeline → clusters → anomaly scores)…")
def _build(kind, key, max_rows, _payload=None):
    art = artifacts()
    if kind == "local":
        raw = read_local(_payload[0], _payload[1], art.features)
    elif kind == "sample":
        raw = read_table(find_sample())
    elif kind == "upload":
        raw = pd.read_csv(io.BytesIO(_payload))
    else:
        raw = synthetic_demo(art, n=max_rows)
    total = load_dataset_info().get("total_rows", 0) if kind == "sample" else 0
    return make_dataset(raw, art, max_rows=max_rows, source=kind, total_rows=total)


def data_source_sidebar():
    with st.sidebar:
        st.divider()
        st.markdown("**Data source**")
        sample = find_sample()
        options = (
            ["Local files (full dataset)"]
            + (["Bundled sample"] if sample else [])
            + ["Upload CSV", "Synthetic demo"]
        )
        choice = st.radio("Data source", options, label_visibility="collapsed")
        max_rows = st.slider(
            "Max flows to load",
            10_000,
            2_100_000,
            100_000,
            step=10_000,
            help=(
                "Random subset analysed by the pages. 100k is fast; the full ~2.1M rows "
                "needs several GB of RAM and a slower first load."
            ),
        )
        ctx = None
        try:
            if choice.startswith("Local"):
                fe = st.text_input(
                    "Cleaned Parquet / Feature CSV path",
                    value=st.session_state.get("fe_path", DEFAULT_CLEANED),
                ).strip().strip('"')
                meta = st.text_input(
                    "Metadata CSV path (Label, optional)",
                    value=st.session_state.get("meta_path", DEFAULT_META),
                ).strip().strip('"')
                st.session_state["fe_path"], st.session_state["meta_path"] = fe, meta
                st.caption("Reads only required columns; later runs are cached.")
                if not os.path.exists(fe):
                    st.error("Data file not found — check the path.")
                else:
                    meta_ok = bool(meta) and os.path.exists(meta)
                    if meta and not meta_ok:
                        st.warning("Metadata file not found — loading without labels.")
                    key = f"{fe}|{os.path.getmtime(fe)}|{meta if meta_ok else ''}"
                    ctx = _build("local", key, max_rows, _payload=(fe, meta if meta_ok else ""))
            elif choice == "Bundled sample":
                key = f"{sample}|{sample.stat().st_mtime}"
                ctx = _build("sample", key, max_rows)
            elif choice == "Synthetic demo":
                ctx = _build("demo", "demo", max_rows)
            else:
                up = st.file_uploader("Feature CSV", type=["csv"])
                st.caption(
                    f"Needs the {len(DEFAULT_FEATURES)} FlowGuard behavioral columns (or raw equivalents). "
                    "An optional `Label` column unlocks evaluation views."
                )
                if up is not None:
                    payload = up.getvalue()
                    ctx = _build("upload", hashlib.md5(payload).hexdigest(), max_rows, _payload=payload)
        except Exception as e:
            st.error(f"Could not load data: {e}")

        if ctx is not None:
            st.caption(
                f"Analysing {len(ctx.df):,} flows"
                + (f" (random sample of {ctx.n_total:,})" if ctx.n_total > len(ctx.df) else "")
                + ("" if ctx.has_label else " · no Label column")
            )
    st.session_state["ctx"] = ctx
    return ctx


def get_ctx():
    return st.session_state.get("ctx")


def get_art():
    return artifacts()