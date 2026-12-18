import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import fg


def render():
    ctx, art = fg.get_ctx(), fg.get_art()
    fg.header("Similarity Search", "Find similar network flows in PCA embedding space", ctx)
    if ctx is None:
        return fg.no_data()

    df, Z = ctx.df, ctx.Z
    n = len(df)
    ids = df["Flow ID"].astype(str).to_numpy()

    c1, c2, c3 = st.columns([1.1, 1.3, 2])
    with c1:
        with st.form("sim_form"):
            by = st.selectbox("Search Type", ["By Flow ID", "By Row Number"])
            fid = st.text_input("Enter Flow ID", value=str(ids[0]))
            row = st.number_input("…or Row Number", 0, max(n - 1, 0), 0, step=1)
            k = st.slider("Top-K Neighbors", 5, 50, 10)
            same = st.checkbox("Only within the same cluster")
            st.form_submit_button("Search", type="primary")

    if by == "By Flow ID":
        hit = np.flatnonzero(ids == fid.strip())
        if len(hit) == 0:
            c2.error(
                f"Flow ID “{fid}” not found in the loaded data. Try a value from the Data Overview sample table."
            )
            return
        qi = int(hit[0])
    else:
        qi = int(row)

    mask = (df["Cluster"].to_numpy() == df["Cluster"].iat[qi]) if same else None
    idx, sims = fg.cosine_topk(Z, qi, k, mask)
    q = df.iloc[qi]

    with c2:
        st.markdown("**Query Flow Summary**")
        fields = [
            ("Flow ID", q["Flow ID"]),
            ("Protocol", q["Protocol"]),
            ("Duration", fg.fmt_seconds(q["Flow Duration"]) if "Flow Duration" in q else "N/A"),
            ("Total Fwd Pkts", int(q["Total Fwd Packet"]) if "Total Fwd Packet" in q else "N/A"),
            ("Total Bwd Pkts", int(q["Total Bwd packets"]) if "Total Bwd packets" in q else "N/A"),
        ]
        if ctx.has_label:
            fields.append(("Label (if any)", q["Label"]))
        fields += [("Cluster", q["ClusterLabel"]), ("Anomaly score", f"{q['AnomalyScore']:.4f}")]
        fg.table(
            pd.DataFrame({"Field": [f for f, _ in fields], "Value": [str(v) for _, v in fields]}),
            height=330,
        )

    with c3:
        s = np.random.default_rng(0).choice(n, min(5000, n), replace=False)
        fig = go.Figure()
        fig.add_scattergl(
            x=Z[s, 0],
            y=Z[s, 1],
            mode="markers",
            name="Other flows",
            marker=dict(size=4, color=fg.NORMAL, opacity=0.5),
        )
        if len(idx) > 0:
            fig.add_scattergl(
                x=Z[idx, 0],
                y=Z[idx, 1],
                mode="markers",
                name="Similar flows",
                marker=dict(size=9, color=fg.ANOMALY),
            )
        fig.add_scatter(
            x=[Z[qi, 0]],
            y=[Z[qi, 1]],
            mode="markers",
            name="Query flow",
            marker=dict(size=16, color="black", symbol="star"),
        )
        fig.update_layout(
            title=f"Similar Flows (Top {len(idx)})",
            xaxis_title="PCA Component 1",
            yaxis_title="PCA Component 2",
        )
        fg.plot(fig, key="sim_scatter", height=370)

    st.markdown(f"**Top {len(idx)} Similar Flows**")
    res = pd.DataFrame({
        "Rank": np.arange(1, len(idx) + 1),
        "Flow ID": ids[idx],
        "Similarity Score": np.round(sims, 4),
        "Protocol": df["Protocol"].to_numpy()[idx],
        "Duration (µs)": df["Flow Duration"].to_numpy()[idx] if "Flow Duration" in df.columns else 0,
    })
    if ctx.has_label:
        res["Label"] = df["Label"].to_numpy()[idx]
    res["Cluster"] = df["ClusterLabel"].to_numpy()[idx]
    fg.table(res, height=380)
    fg.download_csv(res, "similar_flows.csv", key="dl_sim")

    cap = f"Neighbours are ranked across all {Z.shape[1]} PCA components, so they can look spread out in this 2-D view."
    if ctx.has_label and len(res) > 0:
        cap = (
            f"{(res['Label'] == q['Label']).mean() * 100:.0f}% of these neighbours share the query's true label ({q['Label']}). "
            + cap
        )
    st.caption(cap)