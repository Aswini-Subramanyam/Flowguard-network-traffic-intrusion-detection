import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import fg


def render():
    ctx, art = fg.get_ctx(), fg.get_art()
    fg.header(
        "Anomaly Detection",
        "Detect unusual traffic with the saved Isolation Forest",
        ctx,
    )
    if ctx is None:
        return fg.no_data()

    df = ctx.df
    scores = df["AnomalyScore"]
    lo, hi = float(scores.min()), float(scores.max())
    if lo == hi:
        hi = lo + 1e-4

    default_thr = float(
        np.clip(
            art.threshold if art.threshold != 0.0 else scores.quantile(0.95),
            lo,
            hi,
        )
    )

    left, mid = st.columns([1, 3])
    with left:
        with st.form("an_form"):
            st.selectbox(
                "Select Method",
                ["Isolation Forest"],
                help="LOF was tested in the notebook (ROC-AUC ~0.43) and not deployed.",
            )
            cont = st.slider(
                "Contamination (%)",
                0.1,
                50.0,
                5.0,
                0.1,
                help="Share of flows to flag (sets the threshold from the loaded scores).",
            )
            manual = st.checkbox("Use manual score threshold instead")
            thr_in = st.slider(
                "Score Threshold",
                lo,
                hi,
                default_thr,
                max((hi - lo) / 200.0, 1e-4),
                format="%.4f",
            )
            st.form_submit_button("Run Detection", type="primary")

        thr = thr_in if manual else float(scores.quantile(1 - cont / 100.0))
        st.caption(
            f"Threshold in use: **{thr:.4f}** · saved default {art.threshold:.4f}"
        )

    flag = scores > thr
    n_flag = int(flag.sum())

    with mid:
        status = np.where(flag, "Anomaly", "Normal")
        fig = fg.hist_fig(
            scores.to_numpy(),
            status,
            nbins=80,
            xtitle="Anomaly Score",
            color_map={"Normal": fg.NORMAL, "Anomaly": fg.ANOMALY},
            title="Anomaly Score Distribution",
        )
        fig.add_vline(x=thr, line_dash="dash", line_color="black")
        fg.plot(fig, key="an_hist", height=360)
        fg.kpis([
            ("Flows flagged", fg.fmt_int(n_flag), None),
            ("Flagged %", f"{n_flag / max(len(df), 1) * 100:.1f}%", None),
            (
                "Median score",
                f"{scores.median():.4f}",
                "Score = -IsolationForest.decision_function; higher = more unusual",
            ),
        ])

    a, b = st.columns([2, 3])
    with a:
        fg.plot(
            fg.donut(
                ["Normal", "Anomalies"],
                [max(len(df) - n_flag, 0), n_flag],
                colors=[fg.NORMAL, fg.ANOMALY],
                title="Anomaly Breakdown",
            ),
            key="an_donut",
            height=360,
        )
    with b:
        st.markdown("**Top Anomalous Records**")
        cols = (
            ["Flow ID", "AnomalyScore"]
            + (["Label"] if ctx.has_label else [])
            + ["ClusterLabel"]
        )
        top_cols = [c for c in cols if c in df.columns]
        top = df.loc[flag, top_cols].sort_values(
            "AnomalyScore", ascending=False
        )
        fg.table(
            top.head(15)
            .rename(columns={"AnomalyScore": "Score", "ClusterLabel": "Cluster"})
            .assign(Score=lambda d: d["Score"].round(4)),
            height=320,
        )

        candidate_cols = [
            "Flow ID",
            "AnomalyScore",
            "ClusterLabel",
            "Protocol",
            "PortGroup",
            "Flow Duration",
            "Total Fwd Packet",
            "Total Bwd packets",
            "Log_Flow Bytes/s",
            "Log_Idle Mean",
        ] + (["Label"] if ctx.has_label else [])
        export_cols = [c for c in candidate_cols if c in df.columns]
        wide = df.loc[flag, export_cols].sort_values(
            "AnomalyScore", ascending=False
        )
        fg.download_csv(
            wide,
            "flagged_flows.csv",
            f"Download all {n_flag:,} flagged flows (CSV)",
        )

    rate = (
        (flag.groupby(df["ClusterLabel"]).mean() * 100)
        .round(1)
        .rename("Flagged %")
        .reset_index()
    )
    rate = rate.sort_values(
        "ClusterLabel", key=lambda s: s.str.split(" ").str[0].astype(int)
    )
    fg.plot(
        px.bar(
            rate,
            x="ClusterLabel",
            y="Flagged %",
            title="Flag Rate by Cluster",
            color_discrete_sequence=[fg.ANOMALY],
        ).update_layout(xaxis_title="Cluster"),
        key="an_rate",
        height=320,
    )

    st.subheader("Evaluation against labels")
    if not ctx.has_label:
        return fg.need_labels("Evaluation")

    y = df["IsAttack"].to_numpy().astype(int)
    yp = flag.to_numpy().astype(int)
    auc = roc_auc_score(y, scores) if 0 < y.sum() < len(y) else float("nan")
    fg.kpis([
        ("ROC-AUC", f"{auc:.4f}", "Threshold-independent; notebook (full data): ~0.68"),
        ("Precision (attack)", f"{precision_score(y, yp, zero_division=0):.2f}", None),
        ("Recall (attack)", f"{recall_score(y, yp, zero_division=0):.2f}", None),
        ("F1 (attack)", f"{f1_score(y, yp, zero_division=0):.2f}", None),
    ])
    st.caption(
        "Isolation Forest finds *unusual* flows. Many CICIDS-2017 attacks (DoS, DDoS, port scans) are dense and "
        "repetitive, so they are not statistical outliers — treat this as a triage signal, not an attack detector."
    )
    x1, x2 = st.columns(2)
    with x1:
        cm = confusion_matrix(y, yp, labels=[0, 1])
        fg.plot(
            px.imshow(
                cm,
                text_auto=",",
                x=["Pred normal", "Pred anomaly"],
                y=["Benign", "Attack"],
                color_continuous_scale="Blues",
                title="Confusion Matrix",
            ),
            key="an_cm",
        )
    with x2:
        det = (flag.groupby(df["Label"]).mean() * 100).round(1).rename("Flagged %")
        det = (
            pd.concat([det, df["Label"].value_counts().rename("Flows")], axis=1)
            .reset_index()
        )
        det = det.rename(columns={det.columns[0]: "Label"})
        det = det[det["Flows"] >= 20].sort_values("Flagged %", ascending=False)
        st.markdown("**Share flagged, by true label** (labels with ≥20 flows)")
        fg.table(det, height=350)