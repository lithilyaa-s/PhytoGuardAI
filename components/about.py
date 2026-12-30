"""Reusable disease encyclopedia and project overview components."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.classes import CLASS_NAMES, DISEASE_DATABASE, get_severity_badge_color


def render_disease_library() -> None:
    """Render searchable reference catalog of all 15 supported plant conditions."""
    st.subheader("Supported crop & disease library", icon=":material/menu_book:")
    st.caption(
        "Browse visual symptoms, pathogens, and treatment guidelines for every class recognized by PhytoGuard AI."
    )

    with st.container(horizontal=True, vertical_alignment="bottom"):
        crop_filter = st.pills(
            "Filter by crop",
            options=["Bell pepper", "Potato", "Tomato"],
            selection_mode="multi",
            key="library_crop_filter",
        )
        status_filter = st.segmented_control(
            "Status",
            options=["All", "Diseased", "Healthy"],
            default="All",
            key="library_status_filter",
        )
        search = st.text_input(
            "Search disease or pathogen",
            type="search",
            placeholder="e.g., blight, virus, copper…",
            key="library_search",
        )

    matched = []
    q = search.strip().lower()
    for key in CLASS_NAMES:
        info = DISEASE_DATABASE[key]
        if crop_filter and info["crop"] not in crop_filter:
            continue
        if status_filter != "All" and info["status"] != status_filter:
            continue
        if q:
            haystack = " ".join(
                [
                    info["display_name"],
                    info["pathogen_type"],
                    info["summary"],
                    " ".join(info["symptoms"]),
                    " ".join(info["organic_treatment"]),
                    " ".join(info["chemical_treatment"]),
                ]
            ).lower()
            if q not in haystack:
                continue
        matched.append(info)

    st.caption(f"Showing {len(matched)} of {len(CLASS_NAMES)} conditions.")

    if not matched:
        st.info("No diseases match the current filters.", icon=":material/search_off:")
        return

    with st.grid(2, gap="medium"):
        for info in matched:
            with st.card(info["display_name"]):
                with st.container(horizontal=True, gap="small"):
                    st.badge(
                        info["status"],
                        color="green" if info["status"] == "Healthy" else "red",
                    )
                    st.badge(f"Severity: {info['severity']}", color=get_severity_badge_color(info["severity"]))
                    st.badge(info["pathogen_type"], color="gray")
                st.markdown(info["summary"])
                with st.expander("View symptoms & treatments", icon=":material/expand_more:"):
                    st.markdown("**Symptoms**")
                    for s in info["symptoms"]:
                        st.markdown(f"- {s}")
                    st.markdown("**Immediate action**")
                    for a in info["immediate_actions"]:
                        st.markdown(f"- {a}")
                    st.markdown("**Chemical / targeted options**")
                    for c in info["chemical_treatment"]:
                        st.markdown(f"- {c}")


def render_about_project() -> None:
    """Render architecture, dataset provenance, and cloud deployment details."""
    st.subheader("About PhytoGuard AI", icon=":material/info:")
    st.markdown(
        "PhytoGuard AI is an end-to-end computer-vision web application built to help growers, "
        "students, and gardeners quickly screen bell pepper, potato, and tomato foliage for common "
        "diseases and take timely, informed action."
    )

    with st.grid(3, gap="medium"):
        with st.card("Model architecture", icon=":material/neurology:"):
            st.markdown(
                "- **Backbone:** MobileNetV2 (ImageNet transfer learning)\n"
                "- **Head:** Dropout → Dense(256, ReLU) → BatchNorm → Softmax(15)\n"
                "- **Optimization:** Label smoothing + capped balanced class weights\n"
                "- **Deployment:** Lightweight `.keras` & quantized `.tflite` exports"
            )
        with st.card("Dataset", icon=":material/database:"):
            st.markdown(
                "- **Source:** PlantVillage (`emmarex/plantdisease` on Kaggle)\n"
                "- **Images:** 20,638 verified RGB leaf images\n"
                "- **Split:** Stratified 75% train / 15% val / 10% test\n"
                "- **Crops:** Bell pepper, potato, and tomato (15 classes)"
            )
        with st.card("Cloud hosting", icon=":material/cloud_upload:"):
            st.markdown(
                "- **Streamlit Community Cloud:** Connect GitHub repo → deploy `app.py`\n"
                "- **Docker / Render / HF Spaces:** Single container running port `8501`\n"
                "- **Mobile browser:** Built-in camera capture via `st.camera_input`"
            )

    summary_rows = [
        {
            "Crop": DISEASE_DATABASE[k]["crop"],
            "Condition": DISEASE_DATABASE[k]["condition"],
            "Status": DISEASE_DATABASE[k]["status"],
            "Pathogen": DISEASE_DATABASE[k]["pathogen_type"],
            "Severity": DISEASE_DATABASE[k]["severity"],
        }
        for k in CLASS_NAMES
    ]
    st.dataframe(
        pd.DataFrame(summary_rows),
        hide_index=True,
        alt="Reference summary table of all 15 supported crop and disease classes",
    )
