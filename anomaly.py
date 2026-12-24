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
from sklearn.neighbors import LocalOutlierFactor

import fg

ISO = "Isolation Forest (Saved)"
LOF = "Local Outlier Factor (LOF)"


def _fmt(val, spec: str = ".4f") -> str:
    if val is None:
        return "—"
    try:
        return f"{float(val):{spec}}"
    except (TypeError, ValueError):
        return str(val)


@st.cache_data(show_spinner="Scoring flows with LOF (20k fit)…")
def _score_lof(_ctx, data_key, n_neighbors: int):
    Z = _ctx.Z
    rng = np.random.default_rng(42)
    fit_idx = rng.choice(len(Z), min(20_000, len(Z)), replace=False)
    lof = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=0.05,
        novelty=True,
        n_jobs=-1,
    )
    lof.fit(Z[fit_idx])
    # Negate decision_function so higher scores = more anomalous (matches Isolation Forest)
    return -lof.decision_function(Z)


def render():
    ctx, art = fg.get_ctx(), fg.get_art()
    m = art.metrics or {}
    fg.header(
        "Anomaly Detection",
        "Detect unusual traffic with Isolation Forest & Local Outlier Factor (LOF)",
        ctx,
    )
    if ctx is None:
        return fg.no_data()

    df = ctx.df

    left, mid = st.columns([1, 3])
    with left:
        method = st.selectbox(
            "Select Method",
            [ISO, LOF],
            help="Isolation Forest is the deployed model; LOF is fitted on a 20k PCA sample for interactive comparison.",
        )

        n_neighbors = 20
        if method == LOF:
            n_neighbors = st.slider(
                "LOF n_neighbors",
                5,
                50,
                20,
                help="Number of nearest neighbors used to estimate local density.",
            )
            scores = pd.Series(
                _score_lof(ctx, (ctx.source, len(df)), n_neighbors),
                index=df.index,
                name="AnomalyScore",
            )
            saved_default = 0.0
        else:
            scores = df["AnomalyScore"]
            saved_default = float(art.threshold)

        lo, hi = float(scores.min()), float(scores.max())
        if lo == hi:
            hi = lo + 1e-4

        default_thr = float(
            np.clip(
                saved_default if saved_default != 0.0 else scores.quantile(0.95),
                lo,
                hi,
            )
        )

        with st.form("an_form"):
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
            f"Method: **{method}** · Threshold in use: **{thr:.4f}**"
            + (f" · saved default {art.threshold:.4f}" if method == ISO else "")
        )

    flag = scores > thr
    n_flag = int(flag.sum())
    df_view = df.assign(AnomalyScore=scores)

    with mid:
        status = np.where(flag, "Anomaly", "Normal")
        fig = fg.hist_fig(
            scores.to_numpy(),
            status,
            nbins=80,
            xtitle="Anomaly Score",
            color_map={"Normal": fg.NORMAL, "Anomaly": fg.ANOMALY},
            title=f"Anomaly Score Distribution ({method})",
        )
        fig.add_vline(x=thr, line_dash="dash", line_color="black")
        fg.plot(fig, key="an_hist", height=360)
        fg.kpis([
            ("Flows flagged", fg.fmt_int(n_flag), None),
            ("Flagged %", f"{n_flag / max(len(df_view), 1) * 100:.1f}%", None),
            (
                "Median score",
                f"{scores.median():.4f}",
                "Score = -decision_function; higher = more unusual",
            ),
        ])

    a, b = st.columns([2, 3])
    with a:
        fg.plot(
            fg.donut(
                ["Normal", "Anomalies"],
                [max(len(df_view) - n_flag, 0), n_flag],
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
        top_cols = [c for c in cols if c in df_view.columns]
        top = df_view.loc[flag, top_cols].sort_values(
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
        export_cols = [c for c in candidate_cols if c in df_view.columns]
        wide = df_view.loc[flag, export_cols].sort_values(
            "AnomalyScore", ascending=False
        )
        fg.download_csv(
            wide,
            "flagged_flows.csv",
            f"Download all {n_flag:,} flagged flows (CSV)",
        )

    rate = (
        (flag.groupby(df_view["ClusterLabel"]).mean() * 100)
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

    y = df_view["IsAttack"].to_numpy().astype(int)
    yp = flag.to_numpy().astype(int)
    auc = roc_auc_score(y, scores) if 0 < y.sum() < len(y) else float("nan")
    nb_auc = m.get("iso_forest_roc_auc") if method == ISO else m.get("lof_roc_auc_50k")
    fg.kpis([
        ("ROC-AUC", f"{auc:.4f}", f"Threshold-independent; notebook benchmark: {_fmt(nb_auc)}"),
        ("Precision (attack)", f"{precision_score(y, yp, zero_division=0):.4f}", None),
        ("Recall (attack)", f"{recall_score(y, yp, zero_division=0):.4f}", None),
        ("F1 (attack)", f"{f1_score(y, yp, zero_division=0):.4f}", None),
    ])
    st.caption(
        "Unsupervised anomaly detectors find *statistically unusual* flows. Many CICIDS-2017 attacks (DoS, DDoS, port scans) are dense and "
        "repetitive, so they are not statistical outliers — treat this as a triage signal, not a supervised attack classifier."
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
                title=f"Confusion Matrix ({method})",
            ),
            key="an_cm",
        )
    with x2:
        det = (flag.groupby(df_view["Label"]).mean() * 100).round(1).rename("Flagged %")
        det = (
            pd.concat([det, df_view["Label"].value_counts().rename("Flows")], axis=1)
            .reset_index()
        )
        det = det.rename(columns={det.columns[0]: "Label"})
        det = det[det["Flows"] >= 20].sort_values("Flagged %", ascending=False)
        st.markdown("**Share flagged, by true label** (labels with ≥20 flows)")
        fg.table(det, height=350)

    with st.expander("Notebook anomaly detection benchmark", expanded=False):
        nb_anom_df = pd.DataFrame([
            {
                "Algorithm": "Isolation Forest",
                "ROC-AUC": _fmt(m.get("iso_forest_roc_auc")),
                "Precision": _fmt(m.get("iso_forest_precision")),
                "Recall": _fmt(m.get("iso_forest_recall")),
                "F1": _fmt(m.get("iso_forest_f1")),
                "Notes": "Deployed (200 trees, full 2.1M flows)",
            },
            {
                "Algorithm": "Local Outlier Factor (LOF)",
                "ROC-AUC": _fmt(m.get("lof_roc_auc_50k")),
                "Precision": _fmt(m.get("lof_precision_50k")),
                "Recall": _fmt(m.get("lof_recall_50k")),
                "F1": _fmt(m.get("lof_f1_50k")),
                "Notes": "Not deployed (20k fit, 50k eval)",
            },
        ])
        fg.table(nb_anom_df)
