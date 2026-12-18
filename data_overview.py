import streamlit as st

import fg


def render():
    ctx, art = fg.get_ctx(), fg.get_art()
    fg.header("Data Overview", "Dataset exploration & summary", ctx)
    if ctx is None:
        return fg.no_data()

    df = ctx.df
    n_att = df.loc[df["IsAttack"], "Label"].nunique() if ctx.has_label else "—"
    normal = f"{(~df['IsAttack']).mean() * 100:.0f}%" if ctx.has_label else "—"
    fg.kpis([
        ("Total Records", fg.fmt_int(ctx.n_total), fg.records_help(ctx)),
        ("Total Features", len(art.features), "Model input columns"),
        ("Labelled Attacks", n_att, "Distinct non-BENIGN labels"),
        ("Normal Traffic", normal, "Share of BENIGN flows"),
    ])

    c1, c2 = st.columns([3, 2])
    with c1:
        if ctx.has_label and "LabelFamily" in df.columns:
            counts = df["LabelFamily"].value_counts()
            fig = fg.donut(counts.index, counts.values, title="Traffic Type Distribution")
        else:
            counts = df["Protocol"].value_counts()
            fig = fg.donut(counts.index, counts.values, title="Protocol Distribution (no Label column)")
        fg.plot(fig, key="do_traffic", height=380)
    with c2:
        n_cat = len([c for c in fg.ONEHOT + fg.CAT_FEATURES if c in art.features])
        fig = fg.donut(
            ["Numerical", "Categorical"],
            [max(len(art.features) - n_cat, 0), n_cat],
            colors=[fg.NORMAL, fg.GREEN],
            title="Feature Types",
        )
        fg.plot(fig, key="do_types", height=380)
        miss = int(df[art.features].isna().sum().sum())
        st.caption(f"Missing values in model features: **{miss:,}** (handled by the pipeline).")

    st.subheader("Sample Data")
    f1, f2, f3 = st.columns(3)
    n = f1.slider("Rows to show", 10, 500, 50)
    clus = f2.multiselect("Cluster", sorted(df["ClusterLabel"].unique(), key=lambda s: int(s.split(" ")[0])))
    only_anom = f3.checkbox("Only anomalous flows")

    view = df
    if clus:
        view = view[view["ClusterLabel"].isin(clus)]
    if only_anom:
        view = view[view["AnomalyScore"] > art.threshold]

    lead = [c for c in ["Flow ID", "Src IP", "Dst IP", "Src IP dec", "Dst IP dec"] if c in view.columns][:3]
    base_cols = [c for c in ["Protocol", "Flow Duration", "Total Fwd Packet", "Total Bwd packets", "Log_Flow Duration", "Log_Idle Mean"] if c in view.columns]
    cols = lead + base_cols + (["Label"] if ctx.has_label else []) + ["ClusterLabel", "AnomalyScore"]
    rename_map = {
        "Src IP": "Source IP",
        "Dst IP": "Destination IP",
        "Flow Duration": "Duration (µs)",
        "Total Fwd Packet": "Total Fwd Pkts",
        "Total Bwd packets": "Total Bwd Pkts",
        "ClusterLabel": "Cluster",
    }
    show = view[cols].head(n).rename(columns=rename_map)
    fg.table(show, height=380)
    fg.download_csv(show, "flowguard_sample_view.csv", "Download this view (CSV)")

    with st.expander("Feature summary statistics"):
        desc = df[art.features].describe().T.reset_index().rename(columns={"index": "Feature"})
        fg.table(desc.round(3))
        fg.download_csv(desc, "feature_summary.csv", key="dl_desc")