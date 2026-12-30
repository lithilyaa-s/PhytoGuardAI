"""Home page: real-time leaf disease detection & actionable recommendations."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from components.hero import render_hero
from components.prediction import render_prediction
from components.recommendation import render_recommendation
from components.uploader import render_uploader
from utils.classes import get_disease_info
from utils.model_loader import load_disease_model, predict_leaf
from utils.preprocess import assess_image_quality

render_hero()

model, class_names, load_error = load_disease_model()
if load_error:
    st.error(load_error, title="Model unavailable", icon=":material/error:")
    st.stop()

image, source_label, filename = render_uploader()

if image is None:
    st.space("small")
    with st.grid(3, gap="medium"):
        with st.card("1. Capture or upload", icon=":material/photo_camera:"):
            st.markdown(
                "Take a close-up photo of **one leaf** on a plain background using your phone "
                "camera, upload an image file, or pick a built-in test sample."
            )
        with st.card("2. Instant AI screening", icon=":material/speed:"):
            st.markdown(
                "MobileNetV2 analyzes leaf lesions, rings, chlorosis, and mottling in "
                "real time and shows the top-5 ranked probabilities."
            )
        with st.card("3. Actionable guidance", icon=":material/healing:"):
            st.markdown(
                "Receive immediate containment steps, organic and fungicide options, "
                "plus prevention habits tailored to the detected condition."
            )
else:
    result_slot = st.container()
    with result_slot.skeleton(height=360):
        quality = assess_image_quality(image)
        prediction = predict_leaf(model, class_names, image, top_k=5)
        info = get_disease_info(prediction["best_class"])

        render_prediction(
            image=image,
            filename=filename or "leaf_image.jpg",
            source_label=source_label or "Uploaded photo",
            prediction=prediction,
            info=info,
            quality=quality,
        )

    render_recommendation(info)

    # Record unique consecutive scans in session history
    history: list[dict[str, object]] = st.session_state.setdefault("scan_history", [])
    scan_sig = f"{filename}:{prediction['best_class']}:{round(prediction['confidence'], 3)}"
    if not history or history[0].get("_sig") != scan_sig:
        history.insert(
            0,
            {
                "_sig": scan_sig,
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Image": filename or "leaf.jpg",
                "Source": source_label or "Upload",
                "Prediction": info["display_name"],
                "Status": info["status"],
                "Severity": info["severity"],
                "Confidence": round(float(prediction["confidence"]) * 100.0, 1),
            },
        )
        # Keep the latest 25 scans
        del history[25:]

# Optional collapsible session scan log
history = st.session_state.get("scan_history", [])
if history:
    exp = st.expander(
        f"Recent scans in this session ({len(history)})",
        icon=":material/history:",
        on_change="rerun",
    )
    if exp.open:
        with exp:
            display_df = pd.DataFrame(history).drop(columns=["_sig"], errors="ignore")
            st.dataframe(
                display_df,
                hide_index=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence (%)",
                        format="%.1f%%",
                        min_value=0,
                        max_value=100,
                    )
                },
                alt="History of leaf scans analyzed during the current browser session",
            )
            if st.button("Clear session history", icon=":material/delete_sweep:", key="clear_history"):
                st.session_state["scan_history"] = []
                st.rerun()
