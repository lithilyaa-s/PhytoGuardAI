"""Cached model loading and real-time inference utilities for PhytoGuard AI.

Prefers the quantized TFLite runtime (~45 ms/image on CPU with XNNPACK) when
available, and falls back transparently to the full Keras model.
"""

from __future__ import annotations

import json
import os
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image

from utils.classes import CLASS_NAMES, get_disease_info
from utils.preprocess import preprocess_for_mobilenetv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "model"
TFLITE_PATH = MODEL_DIR / "plant_disease_model.tflite"
KERAS_PATH = MODEL_DIR / "plant_disease_model.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
METRICS_PATH = MODEL_DIR / "metrics.json"
SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"


class ModelRunner:
    """Thread-safe wrapper presenting a uniform predict(batch) API for TFLite or Keras."""

    def __init__(self, backend: str, model_obj: Any) -> None:
        self.backend = backend
        self._model = model_obj
        self._lock = threading.Lock()
        if backend == "tflite":
            self._input_index = model_obj.get_input_details()[0]["index"]
            self._output_index = model_obj.get_output_details()[0]["index"]

    def predict_probs(self, batch: np.ndarray) -> np.ndarray:
        """Run a single preprocessed batch (1, 224, 224, 3) and return 1D probabilities."""
        with self._lock:
            if self.backend == "tflite":
                self._model.set_tensor(self._input_index, batch.astype(np.float32, copy=False))
                self._model.invoke()
                return np.asarray(self._model.get_tensor(self._output_index)[0], dtype=np.float32)
            return np.asarray(self._model(batch, training=False).numpy()[0], dtype=np.float32)


def _ensure_keras_home() -> None:
    """Keep Keras writable even in restricted or read-only cloud home directories."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    if "KERAS_HOME" not in os.environ:
        fallback = PROJECT_ROOT / ".keras_cache"
        try:
            fallback.mkdir(parents=True, exist_ok=True)
            os.environ["KERAS_HOME"] = str(fallback)
        except OSError:
            pass


@st.cache_resource(show_spinner="Loading disease detection model…")
def load_disease_model() -> tuple[ModelRunner | None, list[str], str | None]:
    """Load the quantized TFLite model (preferred) or Keras model once per server process."""
    _ensure_keras_home()

    class_names = list(CLASS_NAMES)
    if CLASS_NAMES_PATH.exists():
        try:
            loaded = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, list) and loaded:
                class_names = loaded
        except Exception:
            pass

    if TFLITE_PATH.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                import tensorflow as tf

                interpreter = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
                interpreter.allocate_tensors()
            return ModelRunner("tflite", interpreter), class_names, None
        except Exception:
            pass

    if KERAS_PATH.exists():
        try:
            import keras

            model = keras.models.load_model(KERAS_PATH, compile=False)
            return ModelRunner("keras", model), class_names, None
        except Exception as exc:
            return None, class_names, f"Could not load model: {exc}"

    return (
        None,
        class_names,
        "Trained model file not found in `model/`. Run `python scripts/train_model.py` first.",
    )


@st.cache_data(ttl="10m")
def load_model_metrics() -> dict[str, Any] | None:
    """Load evaluation metrics produced by scripts/train_model.py."""
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(ttl="10m")
def list_sample_images() -> list[dict[str, str]]:
    """Return available held-out sample leaf images for instant demo predictions."""
    if not SAMPLES_DIR.exists():
        return []
    samples: list[dict[str, str]] = []
    for path in sorted(SAMPLES_DIR.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        class_key = path.stem
        info = get_disease_info(class_key)
        samples.append(
            {
                "class_key": class_key,
                "label": info["display_name"],
                "crop": info["crop"],
                "status": info["status"],
                "path": str(path),
            }
        )
    return samples


def predict_leaf(
    model: ModelRunner,
    class_names: list[str],
    image: Image.Image,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run single-image inference and return ranked top-k predictions + latency."""
    batch = preprocess_for_mobilenetv2(image)
    t0 = time.perf_counter()
    probs = model.predict_probs(batch)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    total = float(probs.sum())
    if total > 0:
        probs = probs / total

    order = np.argsort(probs)[::-1]
    top_indices = order[: min(top_k, len(class_names))]

    top_predictions = []
    for idx in top_indices:
        class_key = class_names[int(idx)]
        info = get_disease_info(class_key)
        top_predictions.append(
            {
                "class_key": class_key,
                "label": info["display_name"],
                "crop": info["crop"],
                "condition": info["condition"],
                "status": info["status"],
                "probability": float(probs[int(idx)]),
            }
        )

    best = top_predictions[0]
    return {
        "best_class": best["class_key"],
        "best_index": int(top_indices[0]),
        "confidence": best["probability"],
        "top_predictions": top_predictions,
        "latency_ms": round(latency_ms, 1),
        "runtime": model.backend,
    }


@st.cache_resource(show_spinner="Preparing Grad-CAM explainer…")
def load_gradcam_bundle() -> tuple[Any | None, str | None]:
    """Lazily load Keras Grad-CAM extractor only when the user requests attention maps."""
    _ensure_keras_home()
    if not KERAS_PATH.exists():
        return None, f"Keras model file not found at `{KERAS_PATH.name}` (required for Grad-CAM)."
    try:
        from utils.gradcam import build_gradcam_components

        return build_gradcam_components(KERAS_PATH), None
    except Exception as exc:
        return None, f"Could not initialize Grad-CAM: {exc}"
