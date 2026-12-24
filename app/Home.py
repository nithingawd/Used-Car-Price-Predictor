"""Streamlit entry point for the used-car price prediction demo."""

from base64 import b64encode
from pathlib import Path

from estimator import estimator_page
import streamlit as st

from components.showroom import showroom_hero
from components.ui import load_theme

COMPONENT_DIR = Path(__file__).parent / "components"


def home_page() -> None:
    """Show the showroom above the same interactive estimator used on its own page."""
    showroom_hero()
    with st.container(key="home-estimator"):
        estimator_page(embedded=True)


def main() -> None:
    """Configure the app, inject the theme and route to the selected page."""
    st.set_page_config(
        page_title="Used Car Price Estimator",
        page_icon=":material/directions_car:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    load_theme()
    st.logo(str(COMPONENT_DIR / "mark.svg"), size="medium")
    motion = (COMPONENT_DIR / "demo-motion.js").read_text(encoding="utf-8")
    number_flow = b64encode((COMPONENT_DIR / "number-flow-0.6.2.mjs").read_bytes()).decode("ascii")
    # st.html executes classic scripts, so import the bundled ES module from there.
    st.html(
        f'<script>import("data:text/javascript;base64,{number_flow}").catch(console.error);'
        f"{motion}</script>",
        unsafe_allow_javascript=True,
    )
    pages = [
        st.Page(home_page, title="Home", default=True),
        st.Page("estimator.py", title="Price estimator", url_path="estimator"),
        st.Page("pages/1_market_explorer.py", title="Market explorer"),
        st.Page("pages/2_model_performance.py", title="Model performance"),
        st.Page("pages/3_about_and_data.py", title="About and data"),
        st.Page(
            "pages/4_compare_algorithms.py",
            title="Compare the algorithms",
            visibility="hidden",
        ),
    ]
    st.navigation(pages, position="top").run()


main()
