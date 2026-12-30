"""Image loading, validation, preprocessing, and foliage quality checks."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE: tuple[int, int] = (224, 224)


def load_image(source: Union[bytes, str, Path, BinaryIO, Image.Image]) -> Image.Image:
    """Load an uploaded file, path, or bytes into an EXIF-corrected RGB PIL image."""
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(BytesIO(source))
    else:
        img = Image.open(source)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def preprocess_for_mobilenetv2(image: Image.Image, target_size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Resize an RGB PIL image and scale pixels to [-1, 1] for MobileNetV2."""
    resized = image.convert("RGB").resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    # Matches keras.applications.mobilenet_v2.preprocess_input exactly without importing TF early
    arr = (arr / 127.5) - 1.0
    return np.expand_dims(arr, axis=0)


def assess_image_quality(image: Image.Image) -> dict[str, object]:
    """Compute lightweight brightness, resolution, and foliage heuristics for user feedback."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    height, width = rgb.shape[:2]

    # Perceived luminance
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    mean_brightness = float(gray.mean())

    # Simple edge/sharpness proxy (gradient magnitude variance)
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    sharpness = float(np.var(gx) + np.var(gy))

    # Rough vegetation ratio (pixels where green is prominent OR yellow/brown leaf tones)
    hsv = np.asarray(image.convert("HSV"), dtype=np.uint8)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # PIL HSV hue is 0..255 mapping 0..360 deg; green+yellow+brown leaf hues roughly 12..120 (17..170 deg)
    foliage_mask = (h >= 12) & (h <= 125) & (s >= 30) & (v >= 25)
    foliage_ratio = float(foliage_mask.mean())

    warnings: list[str] = []
    if min(width, height) < 128:
        warnings.append(
            f"Low resolution ({width}×{height}px). A sharper close-up leaf photo improves accuracy."
        )
    if mean_brightness < 45:
        warnings.append("Image appears very dark. Try taking the photo in bright, indirect daylight.")
    elif mean_brightness > 225:
        warnings.append("Image appears overexposed. Avoid harsh flash or direct glare on the leaf.")
    if sharpness < 120:
        warnings.append("Image may be slightly blurry. Hold steady and focus on the affected spots.")
    if foliage_ratio < 0.12:
        warnings.append(
            "Low green/leaf color detected — make sure the frame is filled mostly by a single leaf."
        )

    return {
        "width": width,
        "height": height,
        "brightness": mean_brightness,
        "sharpness": sharpness,
        "foliage_ratio": foliage_ratio,
        "warnings": warnings,
    }


def compute_lesion_attention_preview(image: Image.Image, target_size: tuple[int, int] = (320, 320)) -> Image.Image:
    """Create a subtle visual overlay highlighting yellowing, brown, or necrotic leaf regions."""
    rgb_img = image.convert("RGB").resize(target_size, Image.Resampling.BILINEAR)
    rgb = np.asarray(rgb_img, dtype=np.float32)
    hsv = np.asarray(rgb_img.convert("HSV"), dtype=np.uint8)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Candidate leaf mask (saturated non-background regions)
    leaf_mask = (s >= 35) & (v >= 25)
    # Candidate stressed/chlorotic/necrotic pixels: yellow/brown hues (10..42) or dark spots on saturated tissue
    yellow_brown = (h >= 8) & (h <= 42) & (s >= 45) & (v >= 30)
    dark_lesion = (h >= 0) & (h <= 50) & (s >= 35) & (v >= 15) & (v <= 95)
    stress_mask = leaf_mask & (yellow_brown | dark_lesion)

    overlay = rgb.copy()
    # Warm amber-red highlight blend strictly over candidate stressed areas
    highlight = np.array([239.0, 68.0, 68.0], dtype=np.float32)
    alpha = np.where(stress_mask, 0.48, 0.0)[..., None]
    overlay = overlay * (1.0 - alpha) + highlight * alpha
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
