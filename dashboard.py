import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import fg


def render():
    ctx, art = fg.get_ctx(), fg.get_art()
    fg.header("Dashboard", "Traffic insights at a glance", ctx)
    if ctx is None:
        return fg.no_data()

    df = ctx.df
    scores = df["AnomalyScore"]
    thr = float(art.threshold) if art.threshold != 0.0 else float(scores.quantile(0.95))
    flag = scores > thr

    dur_series = df["Flow Duration"] if "Flow Duration" in df.columns else None
    n_clusters = int(df["Cluster"].nunique()) if "Cluster" in df.columns else art.n_clusters

    fg.kpis([
        ("Total Records", fg.fmt_int(ctx.n_total), fg.records_help(ctx)),
        (
            "Anomalies Detected",
            f"{int(flag.sum()):,} ({flag.mean() * 100:.1f}%)",
            f"Flows with score > {thr:.4f}",
        ),
        (
            "Behavioral Clusters",
            n_clusters,
            f"K-Means (k={art.n_clusters}) on {art.n_components} PCA comps ({len(art.features)} features)",
        ),
        (
            "Avg. Flow Duration",
            fg.fmt_seconds(dur_series.mean()) if dur_series is not None else "N/A",
            (
                f"Median {fg.fmt_seconds(dur_series.median())} (mean is skewed by long flows)"
                if dur_series is not None
                else None
            ),
        ),
    ])

    bins = fg.sequence_bins(df)
    pos = (bins.groupby(bins).first() + 0.5) / 40 * 100
    a, b = st.columns(2)
    with a:
        t = pd.DataFrame({"Capture position (%)": pos, "Flows": bins.groupby(bins).size()})
        fg.plot(
            px.line(t, x="Capture position (%)", y="Flows", title="Traffic Over Capture Sequence"),
            key="db_traf",
            height=320,
        )
    with b:
        t = pd.DataFrame({"Capture position (%)": pos, "Anomalies": flag.groupby(bins).sum()})
        fg.plot(
            px.line(
                t,
                x="Capture position (%)",
                y="Anomalies",
                title="Anomalies Over Capture Sequence",
                color_discrete_sequence=[fg.ANOMALY],
            ),
            key="db_anom",
            height=320,
        )
    st.caption(
        "No usable timestamp exists in the data, so the x-axis shows position in the file (assumed to follow capture order)."
    )

    c, d = st.columns(2)
    with c:
        p = df["Protocol"].value_counts()
        fg.plot(fg.donut(p.index, p.values, title="Traffic by Protocol"), key="db_proto", height=340)
    with d:
        if ctx.has_label and "LabelFamily" in df.columns:
            top = (
                df.loc[flag, "LabelFamily"]
                .value_counts()
                .head(8)
                .rename_axis("Category")
                .reset_index(name="Anomalous flows")
            )
            title = "Top Attack Categories Among Flagged Flows"
        else:
            top = (
                df.loc[flag, "PortGroup"]
                .value_counts()
                .rename_axis("Category")
                .reset_index(name="Anomalous flows")
            )
            title = "Flagged Flows by Port Group (no Label column)"
        fg.plot(
            px.bar(
                top,
                x="Anomalous flows",
                y="Category",
                orientation="h",
                title=title,
                color_discrete_sequence=[fg.NORMAL],
            ).update_layout(yaxis={"autorange": "reversed"}),
            key="db_cat",
            height=340,
        )

    cmap = fg.cluster_colors(df["ClusterLabel"])
    e, f = st.columns(2)
    with e:
        cnt = df["ClusterLabel"].value_counts().rename_axis("Cluster").reset_index(name="Flows")
        cnt = cnt.sort_values("Cluster", key=lambda s: s.str.split(" ").str[0].astype(int))
        fg.plot(
            px.bar(
                cnt,
                x="Cluster",
                y="Flows",
                color="Cluster",
                color_discrete_map=cmap,
                log_y=True,
                title=f"Flows by Cluster (k={n_clusters})",
            ).update_layout(showlegend=False),
            key="db_cl",
        )
    with f:
        r = (flag.groupby(df["ClusterLabel"]).mean() * 100).round(1).rename("Flagged %").reset_index()
        r = r.sort_values("ClusterLabel", key=lambda s: s.str.split(" ").str[0].astype(int))
        fg.plot(
            px.bar(
                r,
                x="ClusterLabel",
                y="Flagged %",
                color="ClusterLabel",
                color_discrete_map=cmap,
                title="Anomaly Flag Rate by Cluster",
            ).update_layout(showlegend=False, xaxis_title="Cluster"),
            key="db_rate",
        )

    # Extra model-aligned behavioral breakdown: Log_Idle Mean & Log_Flow Duration by cluster
    timing_cols = [col for col in ["Log_Flow Duration", "Log_Idle Mean"] if col in df.columns]
    if timing_cols:
        st.subheader("Cluster Timing & Idle Signature (21-Feature Model)")
        med_df = df.groupby("ClusterLabel")[timing_cols].median().round(2).reset_index()
        med_df = med_df.sort_values("ClusterLabel", key=lambda s: s.str.split(" ").str[0].astype(int))
        fg.table(med_df, height=220)