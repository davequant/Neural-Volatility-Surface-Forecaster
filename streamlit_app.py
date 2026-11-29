"""Streamlit entry point: the research results page, refreshed with live data.

Run locally with `make app` (or `streamlit run streamlit_app.py`). On Streamlit
Community Cloud, point the app at this file. The interactive dashboard is the
second page in the top navigation (views/dashboard.py).
"""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from nvsf import pipeline
from nvsf.config import load_config
from nvsf.results import snapshot_paths
from nvsf.webpage import render_page

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="VolFore: SPX Vol Surface Forecaster", page_icon="📈", layout="wide",
                   initial_sidebar_state="auto")
logging.basicConfig(level=logging.INFO)
cfg = load_config(ROOT / "configs" / "default.toml")


@st.cache_data(ttl=6 * 3600, show_spinner="Downloading the latest CBOE, FRED and Yahoo data...")
def page_html() -> str:
    pipeline.download_all(cfg)
    if not snapshot_paths(cfg):  # fresh server: take today's option snapshot for the surface
        try:
            pipeline.take_snapshot(cfg)
        except Exception as e:  # the page still renders without a surface
            logging.warning("option snapshot unavailable: %s", e)
    return render_page(cfg, ROOT / "web" / "results_page.html")


def results_page() -> None:
    st.markdown("<style>.block-container{padding:0.5rem 0.5rem 0 0.5rem;max-width:100%}"
                "header[data-testid='stHeader']{background:transparent}</style>", unsafe_allow_html=True)
    try:
        components.html(page_html(), height=6600, scrolling=True)
    except Exception as e:
        st.error(f"The results could not be built: {e}")


st.navigation([
    st.Page(results_page, title="Results", icon="📊", default=True),
    st.Page(ROOT / "views" / "dashboard.py", url_path="dashboard", title="Dashboard", icon="🧭"),
], position="top").run()
