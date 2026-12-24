import pandas as pd
import streamlit as st

import fg


def _fmt(val, spec: str = ".4f", suffix: str = "") -> str:
    if val is None:
        return "—"
    try:
        return f"{float(val):{spec}}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def render():
    ctx, art = fg.get_ctx(), fg.get_art()
    m = art.metrics or {}
    pca_var = float(m.get("pca_explained_variance_pct", 97.9))

    fg.header("Overview", "Project introduction & summary · CICIDS-2017", ctx)
    st.markdown(
        '<div style="display:flex;align-items:center;gap:1rem">'
        + fg.brand_img(78)
        + '<div><div class="fg-hero">Flow<span>Guard</span></div>'
        '<div class="fg-hero-sub">Intelligent Network Traffic Profiling &amp; Anomaly Detection</div></div></div>',
        unsafe_allow_html=True,
    )
    st.write(
        "Unsupervised learning on 2,096,808 CICIDS-2017 network flow records: profile normal behaviour, "
        "group flows into behavioural clusters, flag unusual flows and find look-alikes — no labels "
        "needed at training time."
    )

    if ctx is not None:
        df = ctx.df
        scores = df["AnomalyScore"]
        thr = float(art.threshold) if art.threshold != 0.0 else float(scores.quantile(0.95))
        flagged = (scores > thr).mean() * 100
        n_att = df.loc[df["IsAttack"], "Label"].nunique() if ctx.has_label else "—"
        n_cl = int(df["Cluster"].nunique()) if "Cluster" in df.columns else art.n_clusters
        fg.kpis([
            ("Records", fg.fmt_int(ctx.n_total), fg.records_help(ctx)),
            ("Features", len(art.features), "9 actual + 10 Log_* + Protocol & PortGroup"),
            ("Attack types", n_att, "Distinct non-BENIGN labels (needs a Label column)"),
            ("Clusters / flagged", f"{n_cl} / {flagged:.1f}%", f"KMeans clusters / share above threshold ({thr:.4f})"),
        ])
    else:
        fg.kpis([
            ("Model features", len(art.features), "9 actual + 10 Log_* + Protocol & PortGroup"),
            ("Behaviour clusters", art.n_clusters, f"Final KMeans cluster count (k={art.n_clusters})"),
            ("PCA components", art.n_components, f"{pca_var:.1f}% explained variance"),
            ("Anomaly threshold", f"{art.threshold:.4f}", "Saved Isolation Forest score threshold"),
        ])
        fg.no_data()

    st.subheader("What you can do")
    items = [
        ("📊 Explore data", "Distributions, correlations, protocols and flow timing/idle behaviour."),
        ("🧩 Discover patterns", f"Inspect the {art.n_clusters} behavioural clusters or re-cluster interactively."),
        ("🚨 Detect anomalies", "Tune the Isolation Forest / LOF threshold and review top flows."),
        ("🔎 Find similar flows", f"Nearest-neighbor / cosine similarity search across {art.n_components} PCA components."),
    ]
    for col, (t, d) in zip(st.columns(4), items):
        with col, st.container(border=True):
            st.markdown(f"**{t}**")
            st.caption(d)

    st.subheader("How the saved model works")
    st.markdown(
        f"`{len(art.features)} features → 3-branch ColumnTransformer (signed_log, RobustScaler, OneHotEncoder) "
        f"→ float32 → PCA ({pca_var:.1f}% variance → {art.n_components} comps) → KMeans (k={art.n_clusters})`\n\n"
        "and, on the same PCA space, an **Isolation Forest** (200 trees, trained on 200k flows) whose anomaly score is compared against a threshold."
    )

    clustering_df = pd.DataFrame([
        {
            "Algorithm": "KMeans",
            "Clusters": m.get("k", art.n_clusters),
            "Silhouette": _fmt(m.get("silhouette_20k"), ".4f"),
            "Davies-Bouldin": _fmt(m.get("davies_bouldin_20k"), ".4f"),
            "Notes": "Selected (2.1M flows, 0% noise)",
        },
        {
            "Algorithm": "Hierarchical (Ward)",
            "Clusters": m.get("k", art.n_clusters),
            "Silhouette": _fmt(m.get("hierarchical_silhouette_5k"), ".4f"),
            "Davies-Bouldin": _fmt(m.get("hierarchical_db_5k"), ".4f"),
            "Notes": "5,000-row cross-validation",
        },
        {
            "Algorithm": f"DBSCAN (eps={m.get('dbscan_best_eps', 0.5)})",
            "Clusters": m.get("dbscan_clusters_found", 8),
            "Silhouette": _fmt(m.get("dbscan_silhouette_10k"), ".4f"),
            "Davies-Bouldin": _fmt(m.get("dbscan_db_10k"), ".4f"),
            "Notes": f"10k sample; {_fmt(m.get('dbscan_noise_pct'), '.2f', '%')} noise",
        },
    ])

    anomaly_df = pd.DataFrame([
        {
            "Algorithm": "Isolation Forest",
            "ROC-AUC": _fmt(m.get("iso_forest_roc_auc"), ".4f"),
            "Precision": _fmt(m.get("iso_forest_precision"), ".4f"),
            "Recall": _fmt(m.get("iso_forest_recall"), ".4f"),
            "F1": _fmt(m.get("iso_forest_f1"), ".4f"),
            "Notes": "Deployed (200 trees, 2.1M)",
        },
        {
            "Algorithm": "Local Outlier Factor",
            "ROC-AUC": _fmt(m.get("lof_roc_auc_50k"), ".4f"),
            "Precision": _fmt(m.get("lof_precision_50k"), ".4f"),
            "Recall": _fmt(m.get("lof_recall_50k"), ".4f"),
            "F1": _fmt(m.get("lof_f1_50k"), ".4f"),
            "Notes": "Not deployed (20k fit, 50k eval)",
        },
    ])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Clustering comparison (from the notebook)**")
        fg.table(clustering_df)
    with c2:
        st.markdown("**Anomaly detection comparison (from the notebook)**")
        fg.table(anomaly_df)
