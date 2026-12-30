"""Prediction results, confidence breakdown chart, and report export component."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

from utils.classes import DiseaseInfo, get_severity_badge_color
from utils.gradcam import generate_gradcam_overlay
from utils.model_loader import load_gradcam_bundle
from utils.preprocess import compute_lesion_attention_preview


def _build_report_text(
    filename: str,
    info: DiseaseInfo,
    prediction: dict[str, Any],
    quality: dict[str, Any],
) -> str:
    """Build a plain-text diagnostic summary for download or field sharing."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "PHYTOGUARD AI — LEAF DIAGNOSTIC REPORT",
        "=" * 46,
        f"Timestamp:        {timestamp}",
        f"Image:            {filename}",
        f"Crop:             {info['crop']}",
        f"Diagnosis:        {info['condition']}",
        f"Health status:    {info['status']}",
        f"Pathogen / cause: {info['pathogen_type']}",
        f"Severity:         {info['severity']}",
        f"Confidence:       {prediction['confidence'] * 100:.1f}%",
        f"Inference time:   {prediction['latency_ms']:.1f} ms",
        "",
        "TOP-5 MODEL PROBABILITIES",
        "-" * 46,
    ]
    for item in prediction["top_predictions"]:
        lines.append(f"  - {item['label']:45s} {item['probability'] * 100:5.1f}%")

    lines.extend(["", "SUMMARY", "-" * 46, info["summary"]])
    lines.extend(["", "IMMEDIATE ACTIONS", "-" * 46])
    lines.extend(f"  • {step}" for step in info["immediate_actions"])
    lines.extend(["", "ORGANIC / BIOLOGICAL TREATMENT", "-" * 46])
    lines.extend(f"  • {step}" for step in info["organic_treatment"])
    lines.extend(["", "CHEMICAL TREATMENT OPTIONS", "-" * 46])
    lines.extend(f"  • {step}" for step in info["chemical_treatment"])
    lines.extend(["", "PREVENTION & MONITORING", "-" * 46])
    lines.extend(f"  • {step}" for step in info["prevention"])

    if quality["warnings"]:
        lines.extend(["", "IMAGE QUALITY NOTES", "-" * 46])
        lines.extend(f"  ! {w}" for w in quality["warnings"])

    lines.extend(
        [
            "",
            "Disclaimer: PhytoGuard AI supports early screening and education. "
            "Always confirm high-severity outbreaks with a local agricultural extension "
            "specialist and follow registered product labels before applying pesticides.",
        ]
    )
    return "\n".join(lines)


def render_prediction(
    image: Image.Image,
    filename: str,
    source_label: str,
    prediction: dict[str, Any],
    info: DiseaseInfo,
    quality: dict[str, Any],
) -> None:
    """Display the inspected leaf image, diagnosis summary, and top-5 probabilities."""
    confidence = float(prediction["confidence"])
    is_healthy = info["status"] == "Healthy"
    sev_color = get_severity_badge_color(info["severity"])

    col_img, col_res = st.columns([1, 1.35], gap="medium")

    with col_img:
        with st.card("Analyzed leaf", icon=":material/image:"):
            view_mode = st.segmented_control(
                "Visualization mode",
                options=["Original", "Grad-CAM", "Stress mask"],
                default="Original",
                key="leaf_view_mode",
                help=(
                    "Grad-CAM highlights the exact leaf regions driving MobileNetV2's prediction; "
                    "Stress mask highlights yellow/brown pixels."
                ),
            )
            display_img = image
            caption_extra = ""
            if view_mode == "Grad-CAM":
                bundle, gc_err = load_gradcam_bundle()
                if gc_err or bundle is None:
                    st.warning(gc_err or "Grad-CAM is unavailable.", title="Grad-CAM unavailable")
                    alt_text = f"Analyzed {info['crop'].lower()} leaf predicted as {info['condition'].lower()}"
                else:
                    display_img, _hm, _cls = generate_gradcam_overlay(
                        bundle,
                        image,
                        class_index=int(prediction.get("best_index", 0)),
                    )
                    caption_extra = " · Grad-CAM attention (warm = stronger focus)"
                    alt_text = (
                        f"Grad-CAM attention heatmap over {info['crop'].lower()} leaf showing "
                        f"model focus for {info['condition'].lower()}"
                    )
            elif view_mode == "Stress mask":
                display_img = compute_lesion_attention_preview(image)
                caption_extra = " · Yellow/brown tissue highlight"
                alt_text = (
                    f"Leaf photo with yellow and brown stress regions highlighted for {info['display_name']}"
                )
            else:
                alt_text = f"Analyzed {info['crop'].lower()} leaf predicted as {info['condition'].lower()}"

            st.image(display_img, alt=alt_text, width="stretch")
            st.caption(
                f"{source_label} · {quality['width']}×{quality['height']}px · "
                f"Foliage ~{quality['foliage_ratio'] * 100:.0f}%{caption_extra}"
            )

    with col_res:
        with st.card("Step 2 — Diagnosis", icon=":material/clinical_notes:"):
            st.subheader(info["display_name"])
            with st.container(horizontal=True, gap="small"):
                st.badge(
                    info["status"],
                    icon=":material/check_circle:" if is_healthy else ":material/warning:",
                    color="green" if is_healthy else "red",
                )
                st.badge(f"Severity: {info['severity']}", color=sev_color)
                st.badge(info["pathogen_type"], color="gray")

            st.progress(
                min(max(confidence, 0.0), 1.0),
                text=f"Model confidence: {confidence * 100:.1f}%  ·  {prediction['latency_ms']:.0f} ms",
            )

            if confidence < 0.60:
                st.warning(
                    "The model is moderately uncertain on this photo. Retake a sharper, "
                    "close-up shot of one leaf against a plain background before acting.",
                    title="Low confidence prediction",
                    icon=":material/help:",
                )
            elif is_healthy:
                st.success(
                    info["summary"],
                    title="Healthy foliage detected",
                    icon=":material/check_circle:",
                )
            else:
                st.error(
                    info["summary"],
                    title=f"{info['condition']} detected",
                    icon=":material/coronavirus:",
                )

            if quality["warnings"]:
                with st.expander(
                    f"Image quality notes ({len(quality['warnings'])})",
                    icon=":material/photo_camera:",
                ):
                    for warning in quality["warnings"]:
                        st.markdown(f"- {warning}")

            report_text = _build_report_text(filename, info, prediction, quality)
            safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in info["class_key"])
            st.download_button(
                "Download diagnostic report (.txt)",
                data=report_text,
                file_name=f"phytoguard_report_{safe_stem}.txt",
                mime="text/plain",
                icon=":material/download:",
                width="stretch",
            )

    # Top-5 probability distribution using Apache ECharts with dataframe source
    top_df = pd.DataFrame(
        [
            {
                "Condition": item["label"],
                "Probability": round(float(item["probability"]), 4),
            }
            for item in prediction["top_predictions"]
        ]
    ).iloc[::-1].reset_index(drop=True)

    with st.card("Top-5 class probabilities", icon=":material/bar_chart:"):
        st.echarts_chart(
            {
                "tooltip": {
                    "trigger": "axis",
                    "axisPointer": {"type": "shadow"},
                    "valueFormatter": "percent",
                },
                "grid": {"left": 8, "right": 48, "top": 12, "bottom": 12, "containLabel": True},
                "dataset": {"source": top_df},
                "xAxis": {
                    "type": "value",
                    "min": 0,
                    "max": 1,
                    "axisLabel": {"formatter": "percent"},
                },
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "Probability", "y": "Condition"},
                        "label": {"show": True, "position": "right", "formatter": "percent"},
                    }
                ],
            },
            height=220,
            alt=(
                f"Top 5 predicted classes led by {info['display_name']} "
                f"at {confidence * 100:.1f} percent confidence"
            ),
        )
