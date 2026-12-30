"""Leaf image uploader supporting file upload, camera capture, and demo samples."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from utils.model_loader import list_sample_images
from utils.preprocess import load_image


def render_uploader() -> tuple[Image.Image | None, str | None, str | None]:
    """Render mobile-friendly input options and return (image, source_label, filename)."""
    with st.card("Step 1 — Provide a leaf image", icon=":material/add_a_photo:"):
        mode = st.segmented_control(
            "Input method",
            options=["Upload photo", "Use camera", "Try a sample"],
            default="Upload photo",
            key="input_method",
            label_visibility="collapsed",
        )

        if mode == "Use camera":
            st.caption("Point your camera at a single leaf in bright, indirect daylight.")
            photo = st.camera_input(
                "Capture leaf photo",
                key="leaf_camera_input",
                label_visibility="collapsed",
            )
            if photo is not None:
                try:
                    return load_image(photo.getvalue()), "Camera capture", "camera_leaf.jpg"
                except Exception as exc:
                    st.error(f"Could not read captured image: {exc}", title="Invalid camera image")
                    return None, None, None
            return None, None, None

        if mode == "Try a sample":
            samples = list_sample_images()
            if not samples:
                st.warning(
                    "No sample images found in `assets/samples/`.",
                    title="Samples unavailable",
                )
                return None, None, None

            labels = [s["label"] for s in samples]
            choice = st.selectbox(
                "Choose a test sample leaf",
                options=labels,
                key="sample_leaf_choice",
                help="Real held-out images from the PlantVillage test split.",
            )
            selected = next(s for s in samples if s["label"] == choice)
            sample_path = Path(selected["path"])
            try:
                img = load_image(sample_path)
                st.caption(f"Loaded held-out test image: `{sample_path.name}`")
                return img, f"Test sample ({selected['crop']})", sample_path.name
            except Exception as exc:
                st.error(f"Could not load sample image: {exc}", title="Sample load error")
                return None, None, None

        # Default: Upload photo
        st.caption("Accepted formats: JPG, JPEG, PNG, or WEBP. Close-up single-leaf photos work best.")
        uploaded = st.file_uploader(
            "Upload leaf image",
            type=["jpg", "jpeg", "png", "webp"],
            key="leaf_file_uploader",
            label_visibility="collapsed",
        )
        if uploaded is not None:
            try:
                return load_image(uploaded.getvalue()), "Uploaded photo", uploaded.name
            except Exception as exc:
                st.error(
                    f"Could not decode the uploaded file: {exc}",
                    title="Unsupported image file",
                )
                return None, None, None

        return None, None, None
