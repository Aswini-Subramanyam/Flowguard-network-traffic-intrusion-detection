from pathlib import Path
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


def render():
    art = fg.get_art()
    m = art.metrics or {}
    sil = m.get("silhouette_20k", 0.8366)
    hc_sil = m.get("hierarchical_silhouette_5k", 0.8347)
    db = m.get("davies_bouldin_20k", 0.2143)
    nmi = m.get("multiclass_nmi", 0.4336)

    fg.header("About FlowGuard", "Project Information")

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
- **High-Separation Clustering (`Silhouette = {sil:.4f}`):** Achieved strong, compact cluster separation across 2.09M+ flows (`Davies-Bouldin = {db:.4f}`, `NMI = {nmi:.4f}`), independently validated by Ward Hierarchical clustering (`{hc_sil:.4f}`).
- **Leak-Free Behavioral Engineering:** Engineered {len(art.features)} pure behavioral features (packet lengths, TCP flags, window sizes, timing, idle/active cycles, backward-side volume, and port groups) compressed into {art.n_components} PCA components.
- **Actionable Traffic Profiling:** Isolates a 99.93%-clean benign baseline alongside a 90.76%-attack Portscan & Probe cluster without using any labels during training.
- **End-to-End Triage Workflow:** Combines K-Means (`k={art.n_clusters}`), Isolation Forest (200 trees), and 10-NN Euclidean similarity search in a unified interactive dashboard.
"""
    )

    with st.container(border=True):
        st.markdown("**Project Info**")
        info_rows = [
            ("Dataset", "CICIDS-2017 (2.09M+ Cleaned Records)"),
            ("Features", f"80+ Raw Features → {len(art.features)} Engineered Behavioral Features"),
            ("Pipeline", f"3-Branch Preprocessor → PCA ({art.n_components} comps) → KMeans (k={art.n_clusters}) + Isolation Forest + 10-NN"),
            ("Tech Stack", "Python, Scikit-learn, Pandas, Plotly, Streamlit, NumPy"),
            ("Developer", "Your Name"),
            ("GitHub", "your-username/flowguard"),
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
        'Project overview, objectives, tech stack &amp; references.'
        '</div>',
        unsafe_allow_html=True,
    )