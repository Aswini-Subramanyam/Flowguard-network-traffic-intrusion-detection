"""FlowGuard — Intelligent Network Traffic Profiling & Anomaly Detection (CICIDS-2017)."""
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fg  # noqa: E402
from views import (  # noqa: E402
    about,
    anomaly,
    clustering,
    dashboard,
    data_overview,
    eda,
    overview,
    similarity,
)

st.set_page_config(page_title="FlowGuard", page_icon="🛡️", layout="wide")
fg.inject_css()

# Light theme + navy sidebar. Streamlit reads .streamlit/config.toml at start-up only,
# so if it was missing we create it and prompt for a single restart.
_CFG = ROOT / ".streamlit" / "config.toml"
if not _CFG.exists():
    _CFG.parent.mkdir(parents=True, exist_ok=True)
    _CFG.write_text(fg.THEME_TOML, encoding="utf-8")
    st.info(
        "Theme file created — stop and restart `streamlit run app.py` once to apply the light theme.",
        icon="🎨",
    )

pages = [
    st.Page(overview.render, title="Overview", icon="🏠", url_path="overview", default=True),
    st.Page(data_overview.render, title="Data Overview", icon="🗂️", url_path="data"),
    st.Page(eda.render, title="EDA", icon="📊", url_path="eda"),
    st.Page(clustering.render, title="Clustering", icon="🧩", url_path="clustering"),
    st.Page(anomaly.render, title="Anomaly Detection", icon="🚨", url_path="anomaly"),
    st.Page(similarity.render, title="Similarity Search", icon="🔎", url_path="similarity"),
    st.Page(dashboard.render, title="Dashboard", icon="📈", url_path="dashboard"),
    st.Page(about.render, title="About", icon="ℹ️", url_path="about"),
]

try:  # hide the default nav so the brand can sit above it
    pg = st.navigation(pages, position="hidden")
    with st.sidebar:
        fg.brand_sidebar()
        for p in pages:
            st.page_link(p)
except TypeError:  # older Streamlit: default navigation
    pg = st.navigation(pages)
    with st.sidebar:
        fg.brand_sidebar()

fg.data_source_sidebar()
pg.run()