"""Train a MobileNetV2 transfer-learning classifier on PlantVillage (15 classes).

Uses a two-stage CPU-friendly pipeline:
1. Extract frozen ImageNet MobileNetV2 bottleneck features (with horizontal-flip
   augmentation on the training split) for fast, deterministic training.
2. Train a regularized, class-weighted Dense classification head with label
   smoothing, early stopping, and cosine/plateau LR scheduling.
3. Assemble and save the complete end-to-end Keras model
   (`model/plant_disease_model.keras`) plus evaluation metrics and metadata.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parent.parent / ".keras_cache"))

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "model"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 64
EPOCHS = 35
SEED = 42


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def make_dataset(split_dir: Path, class_names: list[str]) -> tf.data.Dataset:
    """Create a deterministic tf.data.Dataset yielding MobileNetV2-scaled images and labels."""
    ds = keras.utils.image_dataset_from_directory(
        split_dir,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        interpolation="bilinear",
    )
    ds = ds.map(
        lambda x, y: (keras.applications.mobilenet_v2.preprocess_input(tf.cast(x, tf.float32)), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return ds.prefetch(tf.data.AUTOTUNE)


def extract_features(
    backbone: keras.Model,
    ds: tf.data.Dataset,
    split_name: str,
    include_hflip: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Run frozen MobileNetV2 over a dataset split and return (features, labels)."""
    t0 = time.perf_counter()
    feats_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []

    total_batches = tf.data.experimental.cardinality(ds).numpy()
    for step, (images, labels) in enumerate(ds, start=1):
        feat = backbone(images, training=False).numpy()
        feats_list.append(feat.astype(np.float32))
        labels_list.append(labels.numpy().astype(np.int32))

        if include_hflip:
            flipped = tf.image.flip_left_right(images)
            feat_flip = backbone(flipped, training=False).numpy()
            feats_list.append(feat_flip.astype(np.float32))
            labels_list.append(labels.numpy().astype(np.int32))

        if step % 25 == 0 or step == total_batches:
            elapsed = time.perf_counter() - t0
            print(f"  [{split_name}] batch {step}/{total_batches} ({elapsed:.1f}s)", flush=True)

    features = np.concatenate(feats_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    print(
        f"  [{split_name}] extracted shape={features.shape} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return features, labels


def build_backbone() -> keras.Model:
    """Instantiate ImageNet-pretrained MobileNetV2 feature extractor."""
    return keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )


def build_head(feature_dim: int, num_classes: int) -> keras.Model:
    """Build regularized classification head operating on MobileNetV2 embeddings."""
    inputs = keras.Input(shape=(feature_dim,), name="embeddings")
    x = keras.layers.Dropout(0.35, name="head_dropout_1")(inputs)
    x = keras.layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=keras.regularizers.l2(1e-4),
        name="head_dense_256",
    )(x)
    x = keras.layers.BatchNormalization(name="head_bn")(x)
    x = keras.layers.Dropout(0.30, name="head_dropout_2")(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="phytoguard_head")


def assemble_end_to_end_model(backbone: keras.Model, head: keras.Model) -> keras.Model:
    """Combine frozen MobileNetV2 backbone + trained head into a single deployable model."""
    backbone.trainable = False
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="leaf_image")
    features = backbone(inputs, training=False)
    outputs = head(features, training=False)
    model = keras.Model(inputs, outputs, name="phytoguard_mobilenetv2")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    set_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = PROCESSED_DIR / "dataset_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing {summary_path}. Run scripts/prepare_data.py first."
        )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    class_names: list[str] = sorted(summary["classes"])
    num_classes = len(class_names)
    print(f"Loaded {num_classes} classes from {summary_path}", flush=True)

    print("\n[1/5] Loading ImageNet MobileNetV2 backbone...", flush=True)
    backbone = build_backbone()

    print("\n[2/5] Extracting bottleneck features...", flush=True)
    train_ds = make_dataset(PROCESSED_DIR / "train", class_names)
    val_ds = make_dataset(PROCESSED_DIR / "val", class_names)
    test_ds = make_dataset(PROCESSED_DIR / "test", class_names)

    x_train, y_train = extract_features(backbone, train_ds, "train", include_hflip=True)
    x_val, y_val = extract_features(backbone, val_ds, "val", include_hflip=False)
    x_test, y_test = extract_features(backbone, test_ds, "test", include_hflip=False)

    # Shuffle augmented train features
    perm = np.random.default_rng(SEED).permutation(len(y_train))
    x_train, y_train = x_train[perm], y_train[perm]

    # Balanced class weights (smoothly capped so tiny classes like Potato___healthy don't over-trigger)
    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=y_train,
    )
    class_weight = {i: float(min(w, 4.0)) for i, w in enumerate(raw_weights)}

    y_train_oh = keras.utils.to_categorical(y_train, num_classes=num_classes)
    y_val_oh = keras.utils.to_categorical(y_val, num_classes=num_classes)

    print("\n[3/5] Training classification head...", flush=True)
    head = build_head(feature_dim=x_train.shape[1], num_classes=num_classes)
    head.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    t_train = time.perf_counter()
    history = head.fit(
        x_train,
        y_train_oh,
        validation_data=(x_val, y_val_oh),
        epochs=EPOCHS,
        batch_size=128,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )
    head_train_seconds = time.perf_counter() - t_train

    print("\n[4/5] Evaluating on held-out test split...", flush=True)
    val_probs = head.predict(x_val, batch_size=256, verbose=0)
    test_probs = head.predict(x_test, batch_size=256, verbose=0)

    val_preds = np.argmax(val_probs, axis=1)
    test_preds = np.argmax(test_probs, axis=1)

    val_acc = float(accuracy_score(y_val, val_preds))
    test_acc = float(accuracy_score(y_test, test_preds))
    macro_f1 = float(f1_score(y_test, test_preds, average="macro"))
    weighted_f1 = float(f1_score(y_test, test_preds, average="weighted"))

    report = classification_report(
        y_test,
        test_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, test_preds)

    print(f"  Validation Accuracy: {val_acc * 100:.2f}%", flush=True)
    print(f"  Test Accuracy:       {test_acc * 100:.2f}%", flush=True)
    print(f"  Test Macro F1:       {macro_f1 * 100:.2f}%", flush=True)
    print(f"  Test Weighted F1:    {weighted_f1 * 100:.2f}%", flush=True)

    print("\n[5/5] Assembling & saving end-to-end model and artifacts...", flush=True)
    full_model = assemble_end_to_end_model(backbone, head)
    model_path = MODEL_DIR / "plant_disease_model.keras"
    full_model.save(model_path)

    # Sanity-check single-image end-to-end inference latency & consistency
    sample_batch = next(iter(test_ds))[0][:1]
    _ = full_model.predict(sample_batch, verbose=0)  # warm-up
    t_inf = time.perf_counter()
    for _ in range(5):
        end_to_end_pred = full_model.predict(sample_batch, verbose=0)
    avg_latency_ms = ((time.perf_counter() - t_inf) / 5.0) * 1000.0
    max_diff = float(np.max(np.abs(end_to_end_pred[0] - test_probs[0])))
    print(
        f"  End-to-end sanity check max prob diff: {max_diff:.2e} | avg latency: {avg_latency_ms:.1f} ms",
        flush=True,
    )

    class_names_path = MODEL_DIR / "class_names.json"
    class_names_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    # Save training history CSV
    hist_df = pd.DataFrame(history.history)
    hist_df.insert(0, "epoch", np.arange(1, len(hist_df) + 1))
    hist_df.to_csv(MODEL_DIR / "training_history.csv", index=False)

    per_class_metrics = []
    for cls in class_names:
        row = report[cls]
        per_class_metrics.append(
            {
                "class_key": cls,
                "precision": round(float(row["precision"]), 4),
                "recall": round(float(row["recall"]), 4),
                "f1_score": round(float(row["f1-score"]), 4),
                "support": int(row["support"]),
                "train_count": int(summary["per_class"][cls]["train"]),
                "val_count": int(summary["per_class"][cls]["val"]),
                "test_count": int(summary["per_class"][cls]["test"]),
            }
        )

    metrics = {
        "architecture": "MobileNetV2 (ImageNet transfer learning)",
        "input_size": list(IMAGE_SIZE),
        "num_classes": num_classes,
        "epochs_trained": int(len(hist_df)),
        "head_train_seconds": round(head_train_seconds, 2),
        "avg_inference_latency_ms": round(avg_latency_ms, 1),
        "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "augmentation": ["Horizontal flip (train split)", "Label smoothing (0.05)", "Capped balanced class weights"],
        "dataset": summary["source"],
        "totals": summary["totals"],
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_weighted_f1": round(weighted_f1, 4),
        "history": {
            "epoch": hist_df["epoch"].astype(int).tolist(),
            "accuracy": [round(float(v), 4) for v in hist_df["accuracy"]],
            "val_accuracy": [round(float(v), 4) for v in hist_df["val_accuracy"]],
            "loss": [round(float(v), 4) for v in hist_df["loss"]],
            "val_loss": [round(float(v), 4) for v in hist_df["val_loss"]],
        },
        "per_class": per_class_metrics,
        "confusion_matrix": cm.astype(int).tolist(),
        "classes": class_names,
    }
    metrics_path = MODEL_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Export float16 TFLite model for fast XNNPACK CPU/mobile inference without int8 accuracy drift
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(full_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_bytes = converter.convert()
        tflite_path = MODEL_DIR / "plant_disease_model.tflite"
        tflite_path.write_bytes(tflite_bytes)
        metrics["tflite_size_mb"] = round(tflite_path.stat().st_size / (1024 * 1024), 2)
        metrics["tflite_precision"] = "float16"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"  Exported float16 TFLite model: {tflite_path} ({metrics['tflite_size_mb']} MB)", flush=True)
    except Exception as exc:
        print(f"  Skipping TFLite export ({exc})", flush=True)

    print(f"\nSaved end-to-end model: {model_path} ({metrics['model_size_mb']} MB)", flush=True)
    print(f"Saved metrics report:   {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
