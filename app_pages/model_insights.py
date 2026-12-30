"""Model performance metrics, training curves, per-class F1, and confusion matrix."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.classes import get_disease_info
from utils.model_loader import load_model_metrics

st.title("Model performance & dataset insights", icon=":material/analytics:")
st.caption(
    "Evaluation results computed on the held-out PlantVillage test split "
    "(10% of images, never seen during training or early stopping)."
)

metrics = load_model_metrics()
if not metrics:
    st.warning(
        "No evaluation metrics found yet (`model/metrics.json`). "
        "Run `python scripts/train_model.py` to train the model and generate this dashboard.",
        title="Metrics unavailable",
        icon=":material/warning:",
    )
    st.stop()

test_acc = float(metrics["test_accuracy"]) * 100.0
val_acc = float(metrics["val_accuracy"]) * 100.0
macro_f1 = float(metrics["test_macro_f1"]) * 100.0
total_images = int(metrics["totals"]["all"])
target_delta = test_acc - 90.0

with st.grid(4, gap="medium"):
    st.metric(
        "Test accuracy",
        f"{test_acc:.2f}%",
        delta=f"{target_delta:+.2f} pp vs 90% goal",
        border=True,
        height="stretch",
    )
    st.metric(
        "Validation accuracy",
        f"{val_acc:.2f}%",
        delta=f"Macro F1 {macro_f1:.1f}%",
        border=True,
        height="stretch",
    )
    st.metric(
        "Dataset images",
        f"{total_images:,}",
        delta=f"{metrics['num_classes']} classes",
        border=True,
        height="stretch",
    )
    st.metric(
        "Model size",
        f"{metrics.get('tflite_size_mb', metrics['model_size_mb']):.1f} MB",
        delta=f"~{metrics['avg_inference_latency_ms']:.0f} ms / image",
        border=True,
        height="stretch",
    )

# Optional Baseline CNN vs MobileNetV2 comparison
baseline = metrics.get("baseline_comparison")
if baseline:
    comp_df = pd.DataFrame(
        [
            {
                "Metric": "Test accuracy",
                "Baseline CNN (scratch)": baseline["test_accuracy"],
                "MobileNetV2 (transfer)": metrics["test_accuracy"],
            },
            {
                "Metric": "Macro F1",
                "Baseline CNN (scratch)": baseline["test_macro_f1"],
                "MobileNetV2 (transfer)": metrics["test_macro_f1"],
            },
            {
                "Metric": "Weighted F1",
                "Baseline CNN (scratch)": baseline["test_weighted_f1"],
                "MobileNetV2 (transfer)": metrics["test_weighted_f1"],
            },
        ]
    )
    gain_pp = (metrics["test_accuracy"] - baseline["test_accuracy"]) * 100.0
    with st.card("Baseline CNN vs. MobileNetV2 transfer learning", icon=":material/compare:"):
        st.caption(
            f"Transfer learning improves held-out test accuracy by **{gain_pp:+.2f} percentage points** "
            f"over a scratch 3-block baseline CNN trained on the same split."
        )
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "percent"},
                "grid": {"left": 8, "right": 16, "top": 36, "bottom": 12, "containLabel": True},
                "dataset": {"source": comp_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
                "series": [
                    {"type": "bar", "name": "Baseline CNN (scratch)"},
                    {"type": "bar", "name": "MobileNetV2 (transfer)"},
                ],
            },
            height=260,
            alt=(
                f"Comparison of scratch baseline CNN at {baseline['test_accuracy']*100:.1f} percent "
                f"versus MobileNetV2 transfer learning at {metrics['test_accuracy']*100:.1f} percent test accuracy"
            ),
        )

# Training curves
hist = metrics["history"]
hist_df = pd.DataFrame(
    {
        "Epoch": [str(e) for e in hist["epoch"]],
        "Train accuracy": hist["accuracy"],
        "Validation accuracy": hist["val_accuracy"],
        "Train loss": hist["loss"],
        "Validation loss": hist["val_loss"],
    }
)

col_acc, col_loss = st.columns(2, gap="medium")
with col_acc:
    with st.card("Training vs. validation accuracy", icon=":material/show_chart:"):
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "grid": {"left": 8, "right": 16, "top": 36, "bottom": 12, "containLabel": True},
                "dataset": {"source": hist_df[["Epoch", "Train accuracy", "Validation accuracy"]]},
                "xAxis": {"type": "category", "name": "Epoch"},
                "yAxis": {
                    "type": "value",
                    "min": 0.5,
                    "max": 1.0,
                    "axisLabel": {"formatter": "percent"},
                },
                "series": [
                    {"type": "line", "name": "Train accuracy", "smooth": True},
                    {"type": "line", "name": "Validation accuracy", "smooth": True},
                ],
            },
            height=300,
            alt=(
                f"Training and validation accuracy over {len(hist_df)} epochs, "
                f"reaching {val_acc:.1f} percent validation accuracy"
            ),
        )

with col_loss:
    with st.card("Training vs. validation loss", icon=":material/trending_down:"):
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 8, "right": 16, "top": 36, "bottom": 12, "containLabel": True},
                "dataset": {"source": hist_df[["Epoch", "Train loss", "Validation loss"]]},
                "xAxis": {"type": "category", "name": "Epoch"},
                "yAxis": {"type": "value"},
                "series": [
                    {"type": "line", "name": "Train loss", "smooth": True},
                    {"type": "line", "name": "Validation loss", "smooth": True},
                ],
            },
            height=300,
            alt=f"Training and validation cross-entropy loss steadily decreasing over {len(hist_df)} epochs",
        )

# Per-class F1 & dataset breakdown
per_class_rows = []
for row in metrics["per_class"]:
    info = get_disease_info(row["class_key"])
    per_class_rows.append(
        {
            "Condition": info["display_name"],
            "Crop": info["crop"],
            "Precision": round(row["precision"], 4),
            "Recall": round(row["recall"], 4),
            "F1 score": round(row["f1_score"], 4),
            "Test support": row["support"],
            "Total images": row["train_count"] + row["val_count"] + row["test_count"],
        }
    )
per_class_df = pd.DataFrame(per_class_rows).sort_values("F1 score", ascending=True).reset_index(drop=True)

with st.card("Per-class test F1 score", icon=":material/equalizer:"):
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "percent"},
            "grid": {"left": 8, "right": 48, "top": 12, "bottom": 12, "containLabel": True},
            "dataset": {"source": per_class_df[["Condition", "F1 score"]]},
            "xAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "encode": {"x": "F1 score", "y": "Condition"},
                    "label": {"show": True, "position": "right", "formatter": "percent"},
                }
            ],
        },
        height=60 + 24 * len(per_class_df),
        alt=f"Per-class test F1 scores across all {len(per_class_df)} plant disease classes",
    )

with st.card("Detailed classification report", icon=":material/table_chart:"):
    report_view = per_class_df.sort_values("F1 score", ascending=False).copy()
    report_view["Precision"] = report_view["Precision"] * 100.0
    report_view["Recall"] = report_view["Recall"] * 100.0
    report_view["F1 score"] = report_view["F1 score"] * 100.0
    st.dataframe(
        report_view,
        hide_index=True,
        column_config={
            "Precision": st.column_config.NumberColumn("Precision (%)", format="%.1f%%"),
            "Recall": st.column_config.NumberColumn("Recall (%)", format="%.1f%%"),
            "F1 score": st.column_config.ProgressColumn(
                "F1 score (%)",
                format="%.1f%%",
                min_value=0,
                max_value=100,
            ),
            "Test support": st.column_config.NumberColumn("Test images", format="%d"),
            "Total images": st.column_config.NumberColumn("Total images", format="%d"),
        },
        alt="Table of precision, recall, F1 score, and image counts for every class",
    )

# Confusion matrix heatmap (row-normalized toggle for clarity on imbalanced classes)
with st.card("Confusion matrix (test split)", icon=":material/grid_on:"):
    normalize = st.toggle(
        "Show row-normalized percentages",
        value=True,
        key="cm_normalize_toggle",
        help="Divides each row by its true class count so smaller classes like healthy potato remain easy to inspect.",
    )
    classes = metrics["classes"]
    short_labels = [get_disease_info(c)["display_name"].replace("Bell pepper", "Pepper") for c in classes]
    cm = metrics["confusion_matrix"]

    heatmap_data = []
    max_val = 100.0 if normalize else 1.0
    for i, row in enumerate(cm):
        row_sum = sum(row) or 1
        for j, count in enumerate(row):
            val = round((count / row_sum) * 100.0, 1) if normalize else int(count)
            if not normalize and val > max_val:
                max_val = float(val)
            heatmap_data.append([j, len(classes) - 1 - i, val])

    st.echarts_chart(
        {
            "tooltip": {"position": "top", "formatter": "{c}"},
            "grid": {"left": 8, "right": 24, "top": 12, "bottom": 12, "containLabel": True},
            "xAxis": {
                "type": "category",
                "data": short_labels,
                "axisLabel": {"rotate": 45, "interval": 0, "fontSize": 10},
            },
            "yAxis": {
                "type": "category",
                "data": list(reversed(short_labels)),
                "axisLabel": {"interval": 0, "fontSize": 10},
            },
            "visualMap": {
                "min": 0,
                "max": max_val,
                "calculable": False,
                "orient": "horizontal",
                "left": "center",
                "bottom": 0,
                "show": False,
            },
            "series": [
                {
                    "name": "Confusion matrix",
                    "type": "heatmap",
                    "data": heatmap_data,
                    "label": {"show": True, "fontSize": 9},
                }
            ],
        },
        height=560,
        alt="Confusion matrix heatmap across all 15 classes showing strong predictions along the diagonal",
    )

with st.expander("Training configuration & exports", icon=":material/settings:"):
    st.markdown(f"- **Architecture:** {metrics['architecture']}")
    st.markdown(f"- **Input resolution:** {metrics['input_size'][0]}×{metrics['input_size'][1]} RGB")
    st.markdown(f"- **Epochs trained:** {metrics['epochs_trained']}")
    st.markdown(f"- **Head training time:** {metrics['head_train_seconds']:.1f} s (frozen feature extraction)")
    st.markdown(f"- **Keras model size:** {metrics['model_size_mb']:.2f} MB")
    if "tflite_size_mb" in metrics:
        st.markdown(f"- **Quantized TFLite size:** {metrics['tflite_size_mb']:.2f} MB (mobile/edge ready)")
    st.markdown("- **Regularization:** " + ", ".join(metrics.get("augmentation", [])))
