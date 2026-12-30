"""Hero header component for PhytoGuard AI."""

from __future__ import annotations

import streamlit as st

from utils.model_loader import load_model_metrics


def render_hero() -> None:
    """Render a calm, editorial header highlighting model status and capabilities."""
    metrics = load_model_metrics()
    acc_label = (
        f"{metrics['test_accuracy'] * 100:.1f}% test accuracy"
        if metrics and "test_accuracy" in metrics
        else "Model pending training"
    )
    latency_label = (
        f"{metrics['avg_inference_latency_ms']:.0f} ms inference"
        if metrics and "avg_inference_latency_ms" in metrics
        else "Real-time ready"
    )

    st.caption("PLANT PATHOLOGY · COMPUTER VISION ADVISORY")
    st.title("PhytoGuard AI")
    st.markdown(
        "Upload or capture a clear photo of a bell pepper, potato, or tomato leaf for "
        "instant disease screening, Grad-CAM visual explanations, and structured treatment guidance."
    )
    with st.container(horizontal=True, gap="small"):
        st.badge(acc_label, icon=":material/verified:", color="green")
        st.badge("15 conditions", icon=":material/category:", color="gray")
        st.badge(latency_label, icon=":material/bolt:", color="gray")
        st.badge("Mobile & desktop", icon=":material/smartphone:", color="gray")
    st.space("xsmall")
