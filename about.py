from pathlib import Path
import pandas as pd
import streamlit as st

import fg


HERO_SHIELD_SVG = """
<svg width="220" height="240" viewBox="0 0 220 240" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="shieldBg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#17345E"/>
      <stop offset="100%" stop-color="#09162B"/>
    </linearGradient>
    <linearGradient id="tealRim" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#5EEAD4"/>
      <stop offset="100%" stop-color="#14B8A6"/>
    </linearGradient>
  </defs>
  <!-- Outer dark navy border -->
  <path d="M110 8 L200 42 V114 C200 172 162 212 110 232 C58 212 20 172 20 114 V42 Z"
        fill="#0B1F3A" stroke="#0B1F3A" stroke-width="4" stroke-linejoin="round"/>
  <!-- Teal inner rim + navy body -->
  <path d="M110 18 L190 48 V114 C190 166 156 202 110 220 C64 202 30 166 30 114 V48 Z"
        fill="url(#shieldBg)" stroke="url(#tealRim)" stroke-width="5" stroke-linejoin="round"/>
  <!-- Network ring & spokes -->
  <g stroke="#7DD3FC" stroke-width="2" opacity="0.75">
    <line x1="110" y1="52" x2="152" y2="72"/>
    <line x1="152" y1="72" x2="164" y2="118"/>
    <line x1="164" y1="118" x2="148" y2="162"/>
    <line x1="148" y1="162" x2="110" y2="180"/>
    <line x1="110" y1="180" x2="72" y2="162"/>
    <line x1="72" y1="162" x2="56" y2="118"/>
    <line x1="56" y1="118" x2="68" y2="72"/>
    <line x1="68" y1="72" x2="110" y2="52"/>
    <line x1="110" y1="52" x2="110" y2="85"/>
    <line x1="152" y1="72" x2="132" y2="96"/>
    <line x1="164" y1="118" x2="140" y2="118"/>
    <line x1="148" y1="162" x2="132" y2="142"/>
    <line x1="110" y1="180" x2="110" y2="148"/>
    <line x1="72" y1="162" x2="88" y2="142"/>
    <line x1="56" y1="118" x2="80" y2="118"/>
    <line x1="68" y1="72" x2="88" y2="96"/>
  </g>
  <!-- Network nodes -->
  <g fill="#FFFFFF" stroke="#5EEAD4" stroke-width="1.5">
    <circle cx="110" cy="52" r="7"/>
    <circle cx="152" cy="72" r="8"/>
    <circle cx="164" cy="118" r="8"/>
    <circle cx="148" cy="162" r="8"/>
    <circle cx="110" cy="180" r="8"/>
    <circle cx="72" cy="162" r="8"/>
    <circle cx="56" cy="118" r="8"/>
    <circle cx="68" cy="72" r="8"/>
  </g>
  <!-- Padlock shackle -->
  <path d="M90 102 V88 C90 76 99 68 110 68 C121 68 130 76 130 88 V102"
        fill="none" stroke="#FFFFFF" stroke-width="10" stroke-linecap="round"/>
  <!-- Padlock body -->
  <rect x="80" y="98" width="60" height="50" rx="8" fill="#FFFFFF"/>
  <!-- Keyhole -->
  <circle cx="110" cy="119" r="6" fill="#0B1F3A"/>
  <path d="M107 122 L105 135 H115 L113 122 Z" fill="#0B1F3A"/>
</svg>
"""


def _find_logo() -> Path | None:
    for candidate in (
        fg.ROOT / "flowguard_logo.png",
        fg.ROOT / "assets" / "flowguard_logo.png",
        fg.DATA / "flowguard_logo.png",
    ):
        if candidate.exists():
            return candidate
    return None


def _fmt(val, spec: str = ".4f", suffix: str = "") -> str:
    if val is None:
        return "—"
    try:
        return f"{float(val):{spec}}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def render():
    art = fg.get_art()
    m = art.metrics or {}

    # Core clustering & PCA metrics
    pca_var = m.get("pca_explained_variance_pct", 97.9)
    sil = m.get("silhouette_20k", 0.8350)
    db = m.get("davies_bouldin_20k", 0.2175)
    ch = m.get("calinski_harabasz_20k", 172523.19)
    ari = m.get("binary_ari", 0.2902)
    nmi = m.get("multiclass_nmi", 0.4336)

    # Cross-validation (Ward & DBSCAN)
    hc_sil = m.get("hierarchical_silhouette_5k", 0.8347)
    hc_db = m.get("hierarchical_db_5k", 0.2219)
    hc_ch = m.get("hierarchical_ch_5k", 45392.29)

    dbscan_eps = m.get("dbscan_best_eps", 0.5)
    dbscan_clusters = m.get("dbscan_clusters_found", 8)
    dbscan_noise = m.get("dbscan_noise_pct", 9.01)
    dbscan_sil = m.get("dbscan_silhouette_10k", 0.7507)
    dbscan_db = m.get("dbscan_db_10k", 0.5592)
    dbscan_ch = m.get("dbscan_ch_10k", 158891.12)

    fg.header("About FlowGuard", "Project Information & Model Evaluation")

    col_left, col_right = st.columns([2, 1], vertical_alignment="center")

    with col_left:
        st.subheader("About FlowGuard")
        st.write(
            "FlowGuard is an unsupervised learning project built to discover hidden patterns "
            "in network traffic and detect anomalous activities using the CICIDS-2017 dataset."
        )

        st.subheader("Objectives")
        st.markdown(
            """
            <div style="line-height:2; font-size:1rem; color:#1B2A41;">
                <div><span style="color:#16A34A; font-weight:700;">✔</span>&nbsp; Explore and understand network traffic data</div>
                <div><span style="color:#16A34A; font-weight:700;">✔</span>&nbsp; Discover natural groupings (clusters) in traffic</div>
                <div><span style="color:#16A34A; font-weight:700;">✔</span>&nbsp; Detect anomalies without labeled data</div>
                <div><span style="color:#16A34A; font-weight:700;">✔</span>&nbsp; Find similar traffic flows</div>
                <div><span style="color:#16A34A; font-weight:700;">✔</span>&nbsp; Provide interactive visual insights</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        logo_path = _find_logo()
        if logo_path is not None:
            st.image(str(logo_path), width=220)
        else:
            st.markdown(
                f'<div style="display:flex; justify-content:center; align-items:center;">{HERO_SHIELD_SVG}</div>',
                unsafe_allow_html=True,
            )

    st.subheader("Key Highlights")
    st.markdown(
        f"""
- **High-Separation Clustering (`Silhouette = {sil:.4f}`):** Achieved strong, compact cluster separation across 2.09M+ flows (`Davies-Bouldin = {db:.4f}`, `Calinski-Harabasz = {ch:,.2f}`, `ARI = {ari:.4f}`, `NMI = {nmi:.4f}`), independently validated by Ward Hierarchical (`{hc_sil:.4f}`) and outperforming DBSCAN (`{dbscan_sil:.4f}` at `eps={dbscan_eps}` with `{dbscan_noise:.2f}%` noise).
- **Leak-Free Behavioral Engineering:** Engineered {len(art.features)} pure behavioral features compressed into {art.n_components} PCA components retaining **`{pca_var:.1f}%`** variance, visually verified via 2D PCA, t-SNE, and UMAP projections.
- **Actionable Traffic Profiling:** Isolates a 99.93%-clean benign baseline alongside a 90.76%-attack Portscan & Probe cluster without using any labels during training.
- **End-to-End Triage Workflow:** Combines K-Means (`k={art.n_clusters}`), Isolation Forest (200 trees, benchmarked against LOF), and 10-NN Euclidean similarity search in a deterministic, high-throughput dashboard.
"""
    )

    st.subheader("Model Evaluation & Benchmarks")

    tab_cluster, tab_anom, tab_perf = st.tabs(
        ["Clustering Comparison", "Anomaly Detection", "Retrieval & Pipeline Performance"]
    )

    with tab_cluster:
        cluster_comp_df = pd.DataFrame([
            {
                "Algorithm": f"K-Means (Final, K={art.n_clusters})",
                "Sample Size": "20,000 (of 2.1M)",
                "Clusters": art.n_clusters,
                "Noise (%)": "0.00%",
                "Silhouette": _fmt(sil, ".4f"),
                "Davies-Bouldin": _fmt(db, ".4f"),
                "Calinski-Harabasz": _fmt(ch, ",.2f"),
            },
            {
                "Algorithm": f"Ward Hierarchical (K={art.n_clusters})",
                "Sample Size": "5,000",
                "Clusters": art.n_clusters,
                "Noise (%)": "0.00%",
                "Silhouette": _fmt(hc_sil, ".4f"),
                "Davies-Bouldin": _fmt(hc_db, ".4f"),
                "Calinski-Harabasz": _fmt(hc_ch, ",.2f"),
            },
            {
                "Algorithm": f"DBSCAN (Best eps={dbscan_eps})",
                "Sample Size": "10,000",
                "Clusters": dbscan_clusters,
                "Noise (%)": _fmt(dbscan_noise, ".2f", "%"),
                "Silhouette": _fmt(dbscan_sil, ".4f"),
                "Davies-Bouldin": _fmt(dbscan_db, ".4f"),
                "Calinski-Harabasz": _fmt(dbscan_ch, ",.2f"),
            },
        ])
        st.dataframe(cluster_comp_df, use_container_width=True, hide_index=True)

    with tab_anom:
        anom_df = pd.DataFrame([
            {
                "Model": "Isolation Forest (Full 2.1M Flows)",
                "ROC-AUC": _fmt(m.get("iso_forest_roc_auc"), ".4f"),
                "Precision": _fmt(m.get("iso_forest_precision"), ".4f"),
                "Recall": _fmt(m.get("iso_forest_recall"), ".4f"),
                "F1-Score": _fmt(m.get("iso_forest_f1"), ".4f"),
            },
            {
                "Model": "Local Outlier Factor (50k Sample)",
                "ROC-AUC": _fmt(m.get("lof_roc_auc_50k"), ".4f"),
                "Precision": _fmt(m.get("lof_precision_50k"), ".4f"),
                "Recall": _fmt(m.get("lof_recall_50k"), ".4f"),
                "F1-Score": _fmt(m.get("lof_f1_50k"), ".4f"),
            },
        ])
        st.dataframe(anom_df, use_container_width=True, hide_index=True)

    with tab_perf:
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        r1c1.metric("10-NN Binary P@10", _fmt(m.get("nn_binary_precision_at_10"), ".2%"))
        r1c2.metric("10-NN Exact P@10", _fmt(m.get("nn_exact_label_precision_at_10"), ".2%"))
        r1c3.metric("10-NN Bounded R@10", _fmt(m.get("nn_exact_label_recall_at_10"), ".2%"))
        r1c4.metric("Cross-Seed Stability (ARI)", _fmt(m.get("cross_seed_ari"), ".4f"))

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        r2c1.metric("Full Pipeline Fit (2.1M)", _fmt(m.get("pipeline_fit_time_sec"), ".2f", " s"))
        r2c2.metric("Inference Throughput", _fmt(m.get("throughput_flows_per_sec"), ",.0f", " /s"))
        r2c3.metric("Peak Inference RAM (10k)", _fmt(m.get("peak_inference_mem_mib"), ".2f", " MiB"))
        r2c4.metric("Repeat Consistency", _fmt(m.get("deterministic_match_pct"), ".1f", "%"))

    with st.container(border=True):
        st.markdown("**Project Info**")
        info_rows = [
            ("Dataset", "CICIDS-2017 (2.09M+ Cleaned Records)"),
            ("Features", f"80+ Raw Features → {len(art.features)} Engineered Behavioral Features"),
            ("Pipeline", f"3-Branch Preprocessor → PCA ({art.n_components} comps, {pca_var:.1f}% var) → KMeans (k={art.n_clusters}) + Isolation Forest + 10-NN"),
            ("Benchmarks", "Ward Hierarchical, DBSCAN (k-distance elbow), LOF, PCA/t-SNE/UMAP"),
            ("Tech Stack", "Python, Scikit-learn, Pandas, Plotly, Streamlit, NumPy"),
            ("Developer", "Aswini"),
            ("GitHub", "https://github.com/Aswini-Subramanyam/Flowguard-network-traffic-intrusion-detection"),
        ]
        for label, value in info_rows:
            c1, c2 = st.columns([1, 3])
            c1.markdown(f"**{label}**")
            c2.write(value)

    st.markdown(
        """
        <div style="border:1px solid #D6E0EE; border-radius:12px; overflow:hidden; margin-top:1.2rem; background:#FFFFFF;">
            <div style="background:#13294B; color:#FFFFFF; text-align:center; padding:0.65rem 1rem; font-size:1.15rem; font-weight:700;">
                Tech Stack
            </div>
            <div style="display:flex; justify-content:space-around; align-items:center; flex-wrap:wrap; gap:1.2rem; padding:1.4rem 1rem;">
                <div style="text-align:center; min-width:80px;">
                    <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/python/python-original.svg" width="46" height="46" />
                    <div style="margin-top:0.45rem; font-size:0.9rem; font-weight:600; color:#1B2A41;">Python</div>
                </div>
                <div style="text-align:center; min-width:80px;">
                    <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/streamlit/streamlit-original.svg" width="46" height="46" />
                    <div style="margin-top:0.45rem; font-size:0.9rem; font-weight:600; color:#1B2A41;">Streamlit</div>
                </div>
                <div style="text-align:center; min-width:80px;">
                    <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/pandas/pandas-original.svg" width="46" height="46" />
                    <div style="margin-top:0.45rem; font-size:0.9rem; font-weight:600; color:#1B2A41;">Pandas</div>
                </div>
                <div style="text-align:center; min-width:80px;">
                    <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/scikitlearn/scikitlearn-original.svg" width="46" height="46" />
                    <div style="margin-top:0.45rem; font-size:0.9rem; font-weight:600; color:#1B2A41;">Scikit-learn</div>
                </div>
                <div style="text-align:center; min-width:80px;">
                    <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/plotly/plotly-original.svg" width="46" height="46" />
                    <div style="margin-top:0.45rem; font-size:0.9rem; font-weight:600; color:#1B2A41;">Plotly</div>
                </div>
                <div style="text-align:center; min-width:80px;">
                    <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/numpy/numpy-original.svg" width="46" height="46" />
                    <div style="margin-top:0.45rem; font-size:0.9rem; font-weight:600; color:#1B2A41;">NumPy</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div style="text-align:center; font-weight:600; margin-top:1.2rem; color:#1F3A5F;">'
        'Project overview, objectives, model benchmarks, tech stack &amp; references.'
        '</div>',
        unsafe_allow_html=True,
    )
