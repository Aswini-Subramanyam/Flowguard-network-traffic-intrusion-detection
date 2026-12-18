import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import fg

CORR_DEFAULT = [
    "Log_Flow Duration",
    "Log_Total Fwd Packet",
    "Log_Flow Bytes/s",
    "Log_Idle Mean",
    "Packet Length Mean",
]


def _slog(v):
    arr = np.asarray(v, dtype=float)
    return np.sign(arr) * np.log1p(np.abs(arr))


def _corr_fig(df, feats):
    corr = df[feats].sample(min(len(df), 30_000), random_state=0).corr(method="spearman").round(2)
    return px.imshow(
        corr,
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu_r",
        text_auto=len(feats) <= 12,
        aspect="auto",
        title="Correlation Heatmap (Spearman)",
    )


def render():
    ctx, art = fg.get_ctx(), fg.get_art()
    fg.header("Exploratory Data Analysis", "Distributions, correlations, protocols, time patterns & key insights", ctx)
    if ctx is None:
        return fg.no_data()

    df = ctx.df
    numeric = [f for f in art.features if f not in fg.ONEHOT and f != "Protocol"]
    default_a = "Log_Flow Duration" if "Log_Flow Duration" in numeric else numeric[0]
    default_b = "Packet Length Mean" if "Packet Length Mean" in numeric else numeric[min(1, len(numeric) - 1)]

    t1, t2, t3, t4 = st.tabs(["Distributions", "Correlations", "Protocols", "Time Analysis"])

    with t1:
        o1, o2 = st.columns([1, 3])
        use_log = o1.checkbox("Signed-log scale", False, help="Apply signed_log1p when viewing raw/unlogged features.")
        color_opts = ["None", "Cluster", "Anomaly status"] + (["Attack vs benign"] if ctx.has_label else [])
        colorby = o2.radio("Colour by", color_opts, horizontal=True)
        groups = cmap = None
        if colorby == "Cluster":
            groups = df["ClusterLabel"].to_numpy()
            cmap = fg.cluster_colors(groups)
        elif colorby == "Anomaly status":
            groups = np.where(df["AnomalyScore"] > art.threshold, "Anomaly", "Normal")
            cmap = {"Normal": fg.NORMAL, "Anomaly": fg.ANOMALY}
        elif colorby == "Attack vs benign":
            groups = np.where(df["IsAttack"], "Attack", "Benign")
            cmap = {"Benign": fg.NORMAL, "Attack": fg.ANOMALY}

        a, b = st.columns(2)
        for col, default, key in ((a, default_a, "a"), (b, default_b, "b")):
            with col:
                feat = st.selectbox("Feature", numeric, index=numeric.index(default), key=f"eda_f_{key}")
                vals = _slog(df[feat]) if use_log else df[feat].to_numpy()
                fg.plot(
                    fg.hist_fig(vals, groups, xtitle=feat, color_map=cmap, title=f"{feat} Distribution"),
                    key=f"eda_h_{key}",
                    height=340,
                )

        c, d = st.columns([2, 3])
        with c:
            pc = df["Protocol"].value_counts().rename_axis("Protocol").reset_index(name="Count")
            fg.plot(
                px.bar(pc, x="Count", y="Protocol", orientation="h", title="Top Protocols", color_discrete_sequence=[fg.NORMAL])
                .update_layout(yaxis={"autorange": "reversed"}),
                key="eda_proto",
                height=340,
            )
        with d:
            corr_feats = [f for f in CORR_DEFAULT if f in numeric]
            if len(corr_feats) >= 2:
                fg.plot(_corr_fig(df, corr_feats), key="eda_corr_top", height=340)

    with t2:
        default_multi = [
            f
            for f in CORR_DEFAULT
            + ["Log_Fwd_Bwd_Pkt_Ratio", "Log_Active Mean", "Packet Length Std", "Down/Up Ratio", "PSH Flag Count"]
            if f in numeric
        ]
        feats = st.multiselect("Features (2–25)", numeric, default=default_multi)
        if len(feats) >= 2:
            fg.plot(_corr_fig(df, feats), key="eda_corr", height=560)
            st.caption("Spearman rank correlation on a ≤30k-row sample — robust to heavy-tailed features.")
        else:
            st.info("Pick at least two features.")

    with t3:
        a, b = st.columns(2)
        pc = df["Protocol"].value_counts().rename_axis("Protocol").reset_index(name="Flows")
        with a:
            fg.plot(
                px.bar(pc, x="Flows", y="Protocol", orientation="h", title="Flows by protocol", color_discrete_sequence=[fg.NORMAL]),
                key="eda_proto2",
            )
        pg = df["PortGroup"].value_counts().rename_axis("Port group").reset_index(name="Flows")
        with b:
            fg.plot(
                px.bar(pg, x="Flows", y="Port group", orientation="h", title="Flows by destination port group", color_discrete_sequence=[fg.GREEN]),
                key="eda_port",
            )
        ct = pd.crosstab(df["Protocol"], df["PortGroup"])
        fg.plot(
            px.imshow(ct, text_auto=True, aspect="auto", color_continuous_scale="Blues", title="Protocol × port group (flow counts)"),
            key="eda_ct",
        )
        if ctx.has_label:
            fg.table((df.groupby("Protocol")["IsAttack"].mean() * 100).round(2).rename("Attack rate %").reset_index())

    with t4:
        st.caption(
            "The data has no usable timestamp, so time patterns are shown via **flow timing** "
            "(duration / IAT / active / idle) and **capture sequence** (position in the file)."
        )
        a, b = st.columns(2)
        timing = [f for f in numeric if f in fg.feature_groups(art.features)["Timing"]]
        with a:
            feat = st.selectbox("Timing feature", timing or numeric, index=0, key="eda_time_f")
            fg.plot(
                fg.hist_fig(df[feat].to_numpy(), None, xtitle=feat, title=f"{feat} Distribution"),
                key="eda_time_h",
                height=340,
            )
        with b:
            bins = fg.sequence_bins(df)
            flag = df["AnomalyScore"] > art.threshold
            seq = pd.DataFrame({
                "Capture position (%)": (bins.groupby(bins).first() + 0.5) / 40 * 100,
                "Flows": bins.groupby(bins).size(),
                "Anomalies": flag.groupby(bins).sum(),
            })
            fg.plot(
                px.line(seq, x="Capture position (%)", y=["Flows", "Anomalies"], title="Flows over capture sequence"),
                key="eda_seq",
                height=340,
            )

        samp = df.sample(min(len(df), 6000), random_state=1)
        x_col = "Log_Flow Duration" if "Log_Flow Duration" in samp.columns else "Flow Duration"
        y_col = "Log_Idle Mean" if "Log_Idle Mean" in samp.columns else "Log_Total Fwd Packet"
        fig = px.scatter(
            samp,
            x=x_col,
            y=y_col,
            color="ClusterLabel",
            opacity=0.6,
            render_mode="webgl",
            color_discrete_map=fg.cluster_colors(df["ClusterLabel"]),
            title=f"{x_col} vs {y_col} (6k sample)",
        )
        fg.plot(fig, key="eda_beh", height=460)