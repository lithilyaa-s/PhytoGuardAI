"""PhytoGuard AI — Plant Disease Detection & Agronomic Advisory Web App."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_icon=":material/eco:",
    layout="wide",
    initial_sidebar_state="auto",
)

# Initialize per-user session state once
st.session_state.setdefault("scan_history", [])

pages = [
    st.Page(
        "app_pages/diagnose.py",
        title="Diagnose leaf",
        icon=":material/eco:",
        help="Upload or capture a leaf photo to detect diseases and get treatment steps.",
        default=True,
    ),
    st.Page(
        "app_pages/model_insights.py",
        title="Model & metrics",
        icon=":material/analytics:",
        help="Inspect MobileNetV2 training curves, test accuracy, and per-class F1 scores.",
    ),
    st.Page(
        "app_pages/library.py",
        title="Disease library",
        icon=":material/menu_book:",
        help="Browse symptoms, treatments, and prevention tips for all 15 supported classes.",
    ),
]

nav = st.navigation(pages)

with st.sidebar:
    st.caption(
        "**PhytoGuard AI** uses a MobileNetV2 transfer-learning CNN trained on "
        "20,638 PlantVillage images across bell pepper, potato, and tomato."
    )
    if st.session_state["scan_history"]:
        st.caption(f"Scans this session: {len(st.session_state['scan_history'])}")

nav.run()
