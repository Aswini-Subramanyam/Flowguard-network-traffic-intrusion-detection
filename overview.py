import streamlit as st

import fg


def render():
    ctx, art = fg.get_ctx(), fg.get_art()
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
            ("Features", len(art.features), "10 actual + 10 Log_* (+ Log_Idle Mean) + Protocol"),
            ("Attack types", n_att, "Distinct non-BENIGN labels (needs a Label column)"),
            ("Clusters / flagged", f"{n_cl} / {flagged:.1f}%", f"KMeans clusters / share above threshold ({thr:.4f})"),
        ])
    else:
        fg.kpis([
            ("Model features", len(art.features), "10 actual + 10 Log_* (+ Log_Idle Mean) + Protocol"),
            ("Behaviour clusters", art.n_clusters, "Final KMeans cluster count (k=5)"),
            ("PCA components", art.n_components, "95% explained variance"),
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
        f"→ float32 → PCA (95% variance → {art.n_components} comps) → KMeans (k={art.n_clusters})`\n"
        "and, on the same PCA space, an **Isolation Forest** (200 trees, trained on 200k flows) whose anomaly score is compared against a threshold."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Clustering comparison (from the notebook)**")
        fg.table(fg.NB_CLUSTERING)
    with c2:
        st.markdown("**Anomaly detection comparison (from the notebook)**")
        fg.table(fg.NB_ANOMALY)