"""Disease encyclopedia and project documentation page."""

from __future__ import annotations

import streamlit as st

from components.about import render_about_project, render_disease_library

st.title("Disease library & project info", icon=":material/menu_book:")

tab_lib, tab_about = st.tabs(
    [
        ":material/local_florist: Disease encyclopedia",
        ":material/info: Architecture & deployment",
    ]
)

with tab_lib:
    render_disease_library()

with tab_about:
    render_about_project()
