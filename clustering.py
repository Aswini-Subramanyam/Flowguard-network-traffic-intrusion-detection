import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

import fg

KM, WARD, DB = ("K-Means", "Hierarchical (Ward, 5k sample)", "DBSCAN (20k sample)")
ALL = "All features"


def _saved_label(art):
    return f"K-Means (saved model, k={art.n_clusters})"


def _fmt(val, spec: str = ".4f", suffix: str = "") -> str:
    if val is None:
        return "—"
    try:
        return f"{float(val):{spec}}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def _space(ctx, choice, idx):
    """Matrix to cluster + 3 coordinates to plot, for the rows in idx."""
    if choice == ALL:
        M = ctx.Z[idx]
        return M, M[:, :3]
    art = ctx.art
    cols = [art.features.index(f) for f in fg.feature_groups(art.features)[choice]]
    if art.pipeline is not None and "preprocessor" in getattr(art.pipeline, "named_steps", {}):
        scaled = art.pipeline.named_steps["preprocessor"].transform(ctx.df.iloc[idx][art.features])
    else:
        scaled = ctx.df.iloc[idx][art.features].to_numpy(dtype=np.float32)
    M = np.asarray(scaled)[:, cols].astype("float32")
    n_c = min(3, M.shape[1], max(1, len(M) - 1))
    viz = PCA(n_components=n_c, random_state=42).fit_transform(M)
    if viz.shape[1] < 3:
        viz = np.hstack([viz, np.zeros((len(viz), 3 - viz.shape[1]))])
    return M, viz


@st.cache_data(show_spinner="Computing elbow curve (k = 2–15)…")
def _sweep(_ctx, data_key, choice):
    idx = np.random.default_rng(42).choice(len(_ctx.df), min(10_000, len(_ctx.df)), replace=False)
    M, _ = _space(_ctx, choice, idx)
    rows = []
    max_k = min(15, max(3, len(M) - 1))
    for k in range(2, max_k + 1):
        km = KMeans(k, n_init=5, random_state=42).fit(M)
        rows.append({
            "Number of Clusters (k)": k,
            "Inertia": km.inertia_,
            "Silhouette": silhouette_score(M, km.labels_, sample_size=min(5000, len(M)), random_state=42),
        })
    return pd.DataFrame(rows)


def _run(algo, ctx, choice, p):
    n = {KM: 50_000, WARD: 5_000, DB: 20_000}[algo]
    idx = np.random.default_rng(42).choice(len(ctx.df), min(n, len(ctx.df)), replace=False)
    M, viz = _space(ctx, choice, idx)
    if algo == KM:
        lab = KMeans(p["k"], n_init=10, random_state=42).fit_predict(M)
    elif algo == WARD:
        lab = AgglomerativeClustering(p["k"], linkage="ward").fit_predict(M)
    else:
        lab = DBSCAN(eps=p["eps"], min_samples=p["min_samples"], n_jobs=-1).fit_predict(M)
    ok = lab != -1
    m = {"Clusters": int(len(set(lab[ok]))), "Noise %": round(float((~ok).mean() * 100), 2)}
    if m["Clusters"] > 1 and int(ok.sum()) > m["Clusters"]:
        m["Silhouette"] = round(
            float(silhouette_score(M[ok], lab[ok], sample_size=min(10_000, int(ok.sum())), random_state=42)),
            4,
        )
        m["Davies-Bouldin"] = round(float(davies_bouldin_score(M[ok], lab[ok])), 4)
        m["Calinski-Harabasz"] = round(float(calinski_harabasz_score(M[ok], lab[ok])), 2)
    return {
        "key": (algo, choice, tuple(sorted(p.items()))),
        "idx": idx,
        "labels": lab,
        "viz": viz,
        "metrics": m,
    }


def _scatter(viz, labels, cmap, dims):
    s = np.random.default_rng(0).choice(len(viz), min(8000, len(viz)), replace=False)
    d = pd.DataFrame(np.asarray(viz)[s][:, :3], columns=["PC1", "PC2", "PC3"]).assign(
        Cluster=np.asarray(labels)[s]
    )
    if dims == "3D":
        fig = px.scatter_3d(
            d,
            x="PC1",
            y="PC2",
            z="PC3",
            color="Cluster",
            color_discrete_map=cmap,
            opacity=0.7,
            title="3D Visualization (PCA)",
        )
        fig.update_traces(marker_size=2)
    else:
        fig = px.scatter(
            d,
            x="PC1",
            y="PC2",
            color="Cluster",
            color_discrete_map=cmap,
            opacity=0.6,
            render_mode="webgl",
            title="2D Visualization (PCA)",
        )
    return fig


def render():
    ctx, art = fg.get_ctx(), fg.get_art()
    m = art.metrics or {}
    fg.header("Clustering", "Unsupervised learning results", ctx)
    if ctx is None:
        return fg.no_data()

    df = ctx.df
    groups = {k: v for k, v in fg.feature_groups(art.features).items() if v}
    saved_opt = _saved_label(art)

    left, right = st.columns([1, 3])
    with left:
        algo = st.selectbox("Select Algorithm", [saved_opt, KM, WARD, DB])
        params, choice = {}, ALL
        if algo == saved_opt:
            st.caption(f"Pre-trained pipeline (k={art.n_clusters}) on all {len(art.features)} features.")
        else:
            choice = st.selectbox(
                "Select Features",
                [ALL] + list(groups),
                help="Re-cluster using only one feature group.",
            )
            if algo in (KM, WARD):
                params["k"] = st.slider("Number of Clusters (k)", 2, 20, art.n_clusters)
            else:
                params["eps"] = st.slider("eps", 0.1, 3.0, float(m.get("dbscan_best_eps", 0.5)), 0.1)
                params["min_samples"] = st.slider("min_samples", 5, 50, 25)
            if st.button("Run Clustering", type="primary"):
                with st.spinner("Clustering…"):
                    st.session_state["clust_run"] = _run(algo, ctx, choice, params)
        dims = st.radio("Plot", ["2D", "3D"], horizontal=True)

    if algo == saved_opt:
        labels = df["ClusterLabel"].to_numpy()
        cmap = fg.cluster_colors(labels)
        viz, view, col = ctx.Z[:, :3], df, "Cluster"
    else:
        run = st.session_state.get("clust_run")
        if not run or run["key"] != (algo, choice, tuple(sorted(params.items()))):
            with right:
                st.info("Set the options and press **Run Clustering**.")
            return
        lab = run["labels"]
        labels = np.where(lab == -1, "Noise", "C" + lab.astype(str))
        cmap = fg.cluster_colors(labels)
        cmap["Noise"] = "#999999"
        viz, view, col = run["viz"], df.iloc[run["idx"]].assign(Cl=labels), "Cl"

    with right:
        if algo != saved_opt:
            fg.kpis([(k, v, None) for k, v in run["metrics"].items()])
        fg.plot(_scatter(viz, labels, cmap, dims), key="cl_scatter", height=470)

    summ = fg.cluster_summary(view, col)
    if col == "Cl":
        summ = summ.rename(columns={"Cl": "Cluster"})
    summ = summ.rename(columns={"Flows": "No. of Records", "Share %": "Percentage"})
    first = ["Cluster"] + (["Name"] if "Name" in summ.columns else []) + ["No. of Records", "Percentage"]
    summ = summ[first + [c for c in summ.columns if c not in first]]

    s1, s2 = st.columns([3, 2])
    with s1:
        st.markdown("**Cluster Summary**")
        fg.table(summ, height=400)
        fg.download_csv(summ, "cluster_summary.csv", key="dl_cs")
    with s2:
        sw = _sweep(ctx, (ctx.source, len(df)), choice)
        fg.plot(
            px.line(sw, x="Number of Clusters (k)", y="Inertia", markers=True, title="Elbow Method (K Selection)"),
            key="cl_elbow",
            height=330,
        )
        fg.plot(
            px.line(sw, x="Number of Clusters (k)", y="Silhouette", markers=True, title="Silhouette vs k"),
            key="cl_sil",
            height=250,
        )

    with st.expander("Cluster composition & algorithm comparison", expanded=False):
        if algo == saved_opt and ctx.has_label:
            top = df["Label"].value_counts().index[:12]
            ct = (
                pd.crosstab(
                    df["ClusterLabel"],
                    df["Label"].where(df["Label"].isin(top), "Other"),
                    normalize="index",
                )
                .mul(100)
                .round(1)
            )
            ct = ct.loc[sorted(ct.index, key=lambda s: int(s.split(" ")[0]))]
            fg.plot(
                px.imshow(
                    ct,
                    text_auto=".0f",
                    aspect="auto",
                    color_continuous_scale="YlGnBu",
                    title="Cluster composition by true label (% of cluster)",
                ),
                key="cl_comp",
                height=440,
            )
            st.caption("Labels were never used in training. Clusters are behavioural groups, not attack classes.")

        st.markdown("**Notebook comparison**")
        nb_clustering_df = pd.DataFrame([
            {
                "Algorithm": "KMeans",
                "Clusters": m.get("k", art.n_clusters),
                "Silhouette": _fmt(m.get("silhouette_20k"), ".4f"),
                "Davies-Bouldin": _fmt(m.get("davies_bouldin_20k"), ".4f"),
                "Calinski-Harabasz": _fmt(m.get("calinski_harabasz_20k"), ",.2f"),
                "Notes": f"Selected (k={m.get('k', art.n_clusters)}): ARI {_fmt(m.get('binary_ari'), '.4f')}, NMI {_fmt(m.get('multiclass_nmi'), '.4f')}",
            },
            {
                "Algorithm": "Hierarchical (Ward)",
                "Clusters": m.get("k", art.n_clusters),
                "Silhouette": _fmt(m.get("hierarchical_silhouette_5k"), ".4f"),
                "Davies-Bouldin": _fmt(m.get("hierarchical_db_5k"), ".4f"),
                "Calinski-Harabasz": _fmt(m.get("hierarchical_ch_5k"), ",.2f"),
                "Notes": "5,000-row PCA sample; Ward linkage",
            },
            {
                "Algorithm": f"DBSCAN (eps={m.get('dbscan_best_eps', 0.5)})",
                "Clusters": m.get("dbscan_clusters_found", 8),
                "Silhouette": _fmt(m.get("dbscan_silhouette_10k"), ".4f"),
                "Davies-Bouldin": _fmt(m.get("dbscan_db_10k"), ".4f"),
                "Calinski-Harabasz": _fmt(m.get("dbscan_ch_10k"), ",.2f"),
                "Notes": f"10k PCA sample; {_fmt(m.get('dbscan_noise_pct'), '.2f', '%')} noise",
            },
        ])
        fg.table(nb_clustering_df)
