"""Streamlit entry point: the CurveCast results page, refreshed with the latest curve.

Run locally with `make app` (or `streamlit run streamlit_app.py`). On Streamlit Community
Cloud, point the app at this file. The interactive dashboard is the second page in the top
navigation (views/dashboard.py).
"""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from ycbr.config import load_config
from ycbr.webpage import render_page

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="CurveCast", page_icon="📈", layout="wide")
logging.basicConfig(level=logging.INFO)
cfg = load_config(ROOT / "configs" / "default.toml")


@st.cache_data(ttl=6 * 3600, show_spinner="Downloading the latest Treasury curve from FRED and the Fed...")
def page_html() -> str:
    from ycbr.live import refresh_live

    try:
        refresh_live(cfg)
    except Exception as e:  # the saved study still renders without fresh data
        logging.warning("live refresh failed: %s", e)
    return render_page(cfg, ROOT / "web" / "results_page.html")


def frame_height() -> int:
    """Tall enough to show the whole page without its own scrollbar, so only the browser's one remains.

    The page is about 11,800 px tall on a laptop or wider screen and grows as the screen narrows. A
    phone or tablet gets a taller frame; if a window is narrower still, the frame scrolls as a fallback.
    """
    ua = (st.context.headers.get("User-Agent") or "").lower()
    if "mobile" in ua or "iphone" in ua:
        return 19300
    if "ipad" in ua or "tablet" in ua or "android" in ua:
        return 14500
    return 12150


def results_page() -> None:
    st.markdown("<style>.block-container{padding:0.5rem 0.5rem 0 0.5rem;max-width:100%}"
                "header[data-testid='stHeader']{background:transparent}</style>", unsafe_allow_html=True)
    try:
        components.html(page_html(), height=frame_height(), scrolling=True)
    except Exception as e:
        st.error(f"The results could not be built: {e}")


st.navigation([
    st.Page(results_page, title="Results", icon="📊", default=True),
    st.Page(ROOT / "views" / "dashboard.py", url_path="dashboard", title="Dashboard", icon="🧭"),
], position="top").run()
