"""Generate all Drive-brief deliverables: .h5 export, baseline CNN benchmark, and static PNG visuals."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".keras_cache"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".keras_cache" / "mpl"))
sys.path.insert(0, str(PROJECT_ROOT))

import keras
import matplotlib
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.classes import get_disease_info
from utils.gradcam import build_gradcam_components, generate_gradcam_overlay
from utils.preprocess import load_image

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "model"
REPORTS_DIR = PROJECT_ROOT / "assets" / "reports"
SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"

BASE_IMG_SIZE = (96, 96)
BASE_BATCH_SIZE = 64
BASE_EPOCHS = 8
SEED = 42


def export_h5_model() -> float:
    """Export legacy HDF5 (.h5) copy alongside .keras and .tflite for rubric compatibility."""
    keras_path = MODEL_DIR / "plant_disease_model.keras"
    h5_path = MODEL_DIR / "plant_disease_model.h5"
    model = keras.models.load_model(keras_path, compile=False)
    model.save(h5_path, save_format="h5")
    size_mb = round(h5_path.stat().st_size / (1024 * 1024), 2)
    print(f"[1/4] Exported HDF5 model: {h5_path} ({size_mb} MB)", flush=True)
    return size_mb


def train_baseline_cnn(class_names: list[str]) -> dict[str, object]:
    """Train a lightweight 3-block scratch CNN on the same split for transfer-learning comparison."""
    print(f"\n[2/4] Training scratch Baseline CNN ({BASE_IMG_SIZE[0]}×{BASE_IMG_SIZE[1]}, {BASE_EPOCHS} epochs)...", flush=True)
    keras.utils.set_random_seed(SEED)
    num_classes = len(class_names)

    def make_ds(split: str, shuffle: bool) -> tf.data.Dataset:
        ds = keras.utils.image_dataset_from_directory(
            PROCESSED_DIR / split,
            labels="inferred",
            label_mode="int",
            class_names=class_names,
            image_size=BASE_IMG_SIZE,
            batch_size=BASE_BATCH_SIZE,
            shuffle=shuffle,
            seed=SEED,
        )
        ds = ds.map(
            lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        return ds.prefetch(tf.data.AUTOTUNE)

    train_ds = make_ds("train", shuffle=True)
    val_ds = make_ds("val", shuffle=False)
    test_ds = make_ds("test", shuffle=False)

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(*BASE_IMG_SIZE, 3)),
            keras.layers.RandomFlip("horizontal"),
            keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            keras.layers.MaxPooling2D(),
            keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            keras.layers.MaxPooling2D(),
            keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dropout(0.35),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="baseline_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    t0 = time.perf_counter()
    hist = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=BASE_EPOCHS,
        verbose=2,
    )
    train_seconds = time.perf_counter() - t0

    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    y_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    test_acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))

    baseline = {
        "architecture": "Baseline 3-block CNN (from scratch)",
        "input_size": list(BASE_IMG_SIZE),
        "epochs": BASE_EPOCHS,
        "parameters": int(model.count_params()),
        "train_seconds": round(train_seconds, 1),
        "val_accuracy": round(float(hist.history["val_accuracy"][-1]), 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_weighted_f1": round(weighted_f1, 4),
        "history": {
            "epoch": list(range(1, BASE_EPOCHS + 1)),
            "accuracy": [round(float(v), 4) for v in hist.history["accuracy"]],
            "val_accuracy": [round(float(v), 4) for v in hist.history["val_accuracy"]],
            "loss": [round(float(v), 4) for v in hist.history["loss"]],
            "val_loss": [round(float(v), 4) for v in hist.history["val_loss"]],
        },
    }
    out_path = MODEL_DIR / "baseline_metrics.json"
    out_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    print(
        f"  Baseline CNN Test Acc: {test_acc * 100:.2f}% | Macro F1: {macro_f1 * 100:.2f}% "
        f"| Time: {train_seconds:.1f}s | Saved: {out_path}",
        flush=True,
    )
    return baseline


def generate_static_charts(metrics: dict[str, object], baseline: dict[str, object]) -> None:
    """Save clean publication-quality PNG figures to assets/reports/."""
    print("\n[3/4] Saving evaluation charts to assets/reports/...", flush=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "font.size": 9})

    # 1. Training curves
    hist = metrics["history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(hist["epoch"], [v * 100 for v in hist["accuracy"]], label="Train accuracy", color="#15803D", lw=2)
    axes[0].plot(hist["epoch"], [v * 100 for v in hist["val_accuracy"]], label="Val accuracy", color="#0369A1", lw=2)
    axes[0].axhline(90, color="#B91C1C", ls="--", lw=1, label="90% target")
    axes[0].set_title("MobileNetV2 Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(70, 100)
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(hist["epoch"], hist["loss"], label="Train loss", color="#15803D", lw=2)
    axes[1].plot(hist["epoch"], hist["val_loss"], label="Val loss", color="#C2410C", lw=2)
    axes[1].set_title("MobileNetV2 Cross-Entropy Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "training_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Confusion matrix (row-normalized)
    classes = metrics["classes"]
    labels = [get_disease_info(c)["display_name"].replace("Bell pepper", "Pepper") for c in classes]
    cm = np.asarray(metrics["confusion_matrix"], dtype=np.float32)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0

    fig, ax = plt.subplots(figsize=(10.5, 9))
    im = ax.imshow(cm_norm, cmap="Greens", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Row-Normalized Test Confusion Matrix (MobileNetV2, 95.76% Accuracy)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm_norm[i, j]
            if val >= 0.5:
                ax.text(
                    j,
                    i,
                    f"{val:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=6.8,
                    color="white" if val > 55 else "#142119",
                )
    fig.colorbar(im, ax=ax, shrink=0.75, label="Row %")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Per-class F1 scores
    rows = sorted(metrics["per_class"], key=lambda r: r["f1_score"])
    names = [get_disease_info(r["class_key"])["display_name"] for r in rows]
    f1s = [r["f1_score"] * 100.0 for r in rows]
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    bars = ax.barh(names, f1s, color="#15803D")
    ax.axvline(90, color="#B91C1C", ls="--", lw=1.2, label="90% target")
    ax.set_xlim(75, 103)
    ax.set_xlabel("Test F1 Score (%)")
    ax.set_title("Per-Class Test F1 Score Across All 15 PlantVillage Classes")
    for bar, score in zip(bars, f1s):
        ax.text(score + 0.4, bar.get_y() + bar.get_height() / 2, f"{score:.1f}%", va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "per_class_f1.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Baseline CNN vs MobileNetV2 comparison
    metric_labels = ["Test Accuracy", "Macro F1", "Weighted F1"]
    base_vals = [
        baseline["test_accuracy"] * 100,
        baseline["test_macro_f1"] * 100,
        baseline["test_weighted_f1"] * 100,
    ]
    tl_vals = [
        metrics["test_accuracy"] * 100,
        metrics["test_macro_f1"] * 100,
        metrics["test_weighted_f1"] * 100,
    ]
    x = np.arange(len(metric_labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    b1 = ax.bar(x - w / 2, base_vals, width=w, label="Baseline CNN (scratch, 96px)", color="#64748B")
    b2 = ax.bar(x + w / 2, tl_vals, width=w, label="MobileNetV2 (transfer learning, 224px)", color="#15803D")
    ax.axhline(90, color="#B91C1C", ls="--", lw=1, label="90% target")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title("Baseline CNN vs. MobileNetV2 Transfer Learning (Held-Out Test Split)")
    for bars_grp in (b1, b2):
        for bar in bars_grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved 4 evaluation PNGs in {REPORTS_DIR}", flush=True)


def generate_gradcam_grid(class_names: list[str]) -> None:
    """Create a 2×3 side-by-side Grad-CAM attention visualization grid on real test leaves."""
    print("\n[4/4] Generating Grad-CAM showcase grid...", flush=True)
    bundle = build_gradcam_components(MODEL_DIR / "plant_disease_model.keras")

    chosen_classes = [
        "Pepper__bell___Bacterial_spot",
        "Potato___Early_blight",
        "Potato___Late_blight",
        "Tomato_Bacterial_spot",
        "Tomato__Tomato_YellowLeaf__Curl_Virus",
        "Tomato_healthy",
    ]
    available = {p.stem: p for p in SAMPLES_DIR.iterdir() if p.is_file()}
    selected = [c for c in chosen_classes if c in available]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.6))
    for ax, cls in zip(axes.ravel(), selected):
        img = load_image(available[cls])
        cls_idx = class_names.index(cls)
        overlay, _hm, _ = generate_gradcam_overlay(bundle, img, class_index=cls_idx, alpha=0.5, display_size=(256, 256))
        orig_resized = img.resize((256, 256))
        # Stitch original (left) and Grad-CAM overlay (right) cleanly
        combined = np.concatenate([np.asarray(orig_resized), np.asarray(overlay)], axis=1)
        ax.imshow(combined)
        ax.set_title(f"{get_disease_info(cls)['display_name']}\n(Original | Grad-CAM)", fontsize=9)
        ax.axis("off")

    fig.suptitle("MobileNetV2 Grad-CAM Attention Maps on Held-Out Test Leaves", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path = REPORTS_DIR / "gradcam_examples.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved Grad-CAM showcase: {out_path}", flush=True)


def main() -> None:
    metrics_path = MODEL_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    class_names = list(metrics["classes"])

    h5_mb = export_h5_model()
    baseline = train_baseline_cnn(class_names)

    metrics["h5_size_mb"] = h5_mb
    metrics["baseline_comparison"] = {
        "architecture": baseline["architecture"],
        "test_accuracy": baseline["test_accuracy"],
        "test_macro_f1": baseline["test_macro_f1"],
        "test_weighted_f1": baseline["test_weighted_f1"],
        "parameters": baseline["parameters"],
        "train_seconds": baseline["train_seconds"],
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    generate_static_charts(metrics, baseline)
    generate_gradcam_grid(class_names)
    print("\nAll report artifacts generated successfully!", flush=True)


if __name__ == "__main__":
    main()
