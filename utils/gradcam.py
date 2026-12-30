"""Real Grad-CAM (Gradient-weighted Class Activation Mapping) for MobileNetV2."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from utils.preprocess import IMAGE_SIZE, preprocess_for_mobilenetv2


def _jet_colormap(heatmap: np.ndarray) -> np.ndarray:
    """Map a normalized [0, 1] 2D heatmap to an RGB uint8 image without Matplotlib/OpenCV."""
    v = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def _find_last_conv_layer(backbone: Any) -> Any:
    """Locate the final 4D spatial activation layer inside the MobileNetV2 backbone."""
    for candidate in ("out_relu", "Conv_1"):
        try:
            return backbone.get_layer(candidate)
        except ValueError:
            continue
    for layer in reversed(backbone.layers):
        output_shape = getattr(layer, "output", None)
        if output_shape is not None and len(getattr(output_shape, "shape", ())) == 4:
            return layer
    raise ValueError("Could not find a 4D convolutional feature layer for Grad-CAM.")


def build_gradcam_components(keras_model_path: Path) -> tuple[Any, Any, Any]:
    """Load the Keras model and split it into (conv_extractor, pooling_layer, head_model) for Grad-CAM."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras

    full_model = keras.models.load_model(keras_model_path, compile=False)
    # Assemble pipeline uses: leaf_image -> mobilenetv2 backbone -> phytoguard_head
    backbone = None
    head = None
    for layer in full_model.layers:
        if isinstance(layer, keras.Model):
            if "mobilenet" in layer.name.lower():
                backbone = layer
            elif "head" in layer.name.lower():
                head = layer

    if backbone is None or head is None:
        raise ValueError(
            f"Expected MobileNetV2 backbone and classification head in {keras_model_path.name}; "
            f"found {[l.name for l in full_model.layers]}"
        )

    last_conv_layer = _find_last_conv_layer(backbone)
    conv_extractor = keras.Model(
        inputs=backbone.inputs,
        outputs=last_conv_layer.output,
        name="gradcam_conv_extractor",
    )
    pooling = keras.layers.GlobalAveragePooling2D(name="gradcam_gap")
    return full_model, conv_extractor, (pooling, head)


def compute_gradcam_heatmap(
    gradcam_bundle: tuple[Any, Any, Any],
    image: Image.Image,
    class_index: int | None = None,
) -> tuple[np.ndarray, int]:
    """Compute a normalized [0, 1] Grad-CAM heatmap and target class index for a PIL image."""
    import tensorflow as tf

    _full_model, conv_extractor, (pooling, head) = gradcam_bundle
    batch = tf.convert_to_tensor(preprocess_for_mobilenetv2(image), dtype=tf.float32)

    # Extract spatial feature maps once, then track gradients strictly through GAP + head
    # (far faster on CPU than backpropagating through the entire MobileNetV2 graph!)
    conv_maps = conv_extractor(batch, training=False)

    with tf.GradientTape() as tape:
        tape.watch(conv_maps)
        pooled = pooling(conv_maps)
        preds = head(pooled, training=False)
        if class_index is None:
            class_index = int(tf.argmax(preds[0]).numpy())
        # Use log-probability (monotonic with logit for softmax stability) as target score
        target_score = tf.math.log(tf.clip_by_value(preds[0, class_index], 1e-7, 1.0))

    grads = tape.gradient(target_score, conv_maps)
    if grads is None:
        raise RuntimeError("Grad-CAM returned empty gradients.")

    # Global-average-pool gradients over spatial HxW axes
    weights = tf.reduce_mean(grads, axis=(1, 2))[0]  # (C,)
    cam = tf.tensordot(conv_maps[0], weights, axes=([2], [0]))  # (H, W)
    cam = tf.nn.relu(cam).numpy().astype(np.float32)

    max_val = float(cam.max())
    if max_val > 1e-8:
        cam = cam / max_val
    else:
        cam = np.zeros_like(cam)

    return cam, class_index


def overlay_gradcam(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    display_size: tuple[int, int] = (384, 384),
) -> Image.Image:
    """Blend a [0, 1] Grad-CAM heatmap over the input leaf photo."""
    base_img = image.convert("RGB").resize(display_size, Image.Resampling.BILINEAR)
    base_arr = np.asarray(base_img, dtype=np.float32)

    hm_img = Image.fromarray((np.clip(heatmap, 0.0, 1.0) * 255.0).astype(np.uint8))
    hm_resized = np.asarray(hm_img.resize(display_size, Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    color_map = _jet_colormap(hm_resized).astype(np.float32)

    # Weight alpha mildly by activation intensity so background stays readable
    eff_alpha = (alpha * (0.25 + 0.75 * hm_resized))[..., None]
    blended = base_arr * (1.0 - eff_alpha) + color_map * eff_alpha
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def generate_gradcam_overlay(
    gradcam_bundle: tuple[Any, Any, Any],
    image: Image.Image,
    class_index: int | None = None,
    alpha: float = 0.48,
    display_size: tuple[int, int] = (384, 384),
) -> tuple[Image.Image, np.ndarray, int]:
    """Convenience helper returning (overlay_image, raw_heatmap, target_class_index)."""
    heatmap, target_idx = compute_gradcam_heatmap(gradcam_bundle, image, class_index=class_index)
    overlay = overlay_gradcam(image, heatmap, alpha=alpha, display_size=display_size)
    return overlay, heatmap, target_idx
