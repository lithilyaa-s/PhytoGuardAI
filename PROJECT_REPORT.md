# Automated Plant Disease Detection Using Deep Learning and Cloud Deployment

**Project Name:** PhytoGuard AI  
**Domain:** Computer Vision · Deep Learning · Agriculture Tech  
**Dataset:** [PlantVillage (`emmarex/plantdisease` on Kaggle)](https://www.kaggle.com/datasets/emmarex/plantdisease)  

---

## 1. Problem Statement & Business Use Cases

Manual crop scouting is slow, labor-intensive, and error-prone, causing delayed interventions and preventable yield losses. **PhytoGuard AI** provides a lightweight, mobile-friendly deep learning web application that classifies leaf diseases in real time from uploaded or camera-captured leaf photos, explains model attention via **Grad-CAM**, and delivers immediately actionable agronomic recommendations.

- **Farmers & home growers:** Instant browser/mobile screening with organic, chemical, and preventive steps.
- **Agri-tech startups:** Reusable TFLite + Streamlit reference architecture for AI crop health monitoring.
- **Education:** Hands-on computer vision, transfer learning, evaluation, and explainable AI (Grad-CAM) showcase.
- **Rural communities:** Low-compute CPU/mobile inference (`4.96 MB` float16 TFLite, `~12 ms/image`).

---

## 2. Dataset Overview & Note on Class Count

- **Source archive:** `data/raw/archive.zip` downloaded from `emmarex/plantdisease` on Kaggle.
- **Note vs. broader PlantVillage benchmark:** While the original PlantVillage academic literature describes ~54,000 images across 38 categories, the linked Kaggle `emmarex/plantdisease` archive contains **20,638 valid RGB leaf images across 15 classes** (bell pepper, potato, and tomato). The archive also contained a duplicate nested copy (`plantvillage/PlantVillage/`); our extraction script (`scripts/prepare_data.py`) explicitly reads only the top-level `PlantVillage/` folder to avoid data leakage.
- **Verification:** `1` non-image file skipped, `0` corrupt images.
- **Stratified split (seed `42`):**
  - **Train:** `15,475` images (`75%`)
  - **Validation:** `3,089` images (`15%`)
  - **Test (held-out):** `2,074` images (`10%`)

---

## 3. Preprocessing & Augmentation

1. **Image hygiene:** EXIF orientation correction and RGB conversion (`utils/preprocess.py`).
2. **Spatial resizing:** Bilinear resize to `224 × 224 × 3` for MobileNetV2 (`96 × 96 × 3` for the lightweight scratch baseline CNN).
3. **Normalization:** Scaled to `[-1, 1]` matching ImageNet MobileNetV2 pretraining (`[0, 1]` for the baseline CNN).
4. **Augmentation & class-imbalance handling:**
   - Horizontal-flip augmentation doubling the effective MobileNetV2 training set (`30,950` embeddings).
   - Capped balanced class weights (max `4.0`) to protect minority classes such as `Potato___healthy` (`152` total images) and `Tomato__Tomato_mosaic_virus` (`373` total images).
   - Label smoothing (`0.05`) and `L2(1e-4)` + Dropout regularization.

---

## 4. Model Development

### 4.1 Baseline CNN (from scratch)
A lightweight 3-block convolutional network (`Conv2D(32) → Conv2D(64) → Conv2D(128) → GlobalAveragePooling → Dropout(0.35) → Dense(128) → Softmax(15)`) trained for `8` epochs on `96 × 96` images from the exact same split (`scripts/generate_report_artifacts.py`).

### 4.2 MobileNetV2 Transfer Learning (production model)
- **Backbone:** ImageNet-pretrained `MobileNetV2` (`include_top=False, pooling='avg'`, `224 × 224 × 3`), chosen for strong spatial accuracy with a tiny cloud/mobile footprint.
- **Classification head:** `Dropout(0.35) → Dense(256, ReLU, L2=1e-4) → BatchNorm → Dropout(0.30) → Dense(15, Softmax)`.
- **Training:** `35` epochs with Adam (`1e-3`), `ReduceLROnPlateau`, and `EarlyStopping(patience=6, restore_best_weights=True)`.
- **Exported formats:**
  - `model/plant_disease_model.keras` (`13.01 MB`, native Keras 3; powers lazy Grad-CAM).
  - `model/plant_disease_model.h5` (`10.24 MB`, legacy HDF5 deliverable).
  - `model/plant_disease_model.tflite` (`4.96 MB`, **float16** XNNPACK runtime powering real-time `~12 ms` web inference with zero accuracy drift).

---

## 5. Evaluation Results

### 5.1 Baseline CNN vs. MobileNetV2 Transfer Learning (Held-Out Test Split, `2,074` images)

| Model | Test Accuracy | Macro F1 | Weighted F1 | Artifact Size |
| --- | ---: | ---: | ---: | ---: |
| **Baseline 3-block CNN (scratch)** | `79.85%` | `75.85%` | `79.61%` | — |
| **MobileNetV2 (transfer learning)** | **`95.76%`** | **`95.56%`** | **`95.78%`** | `4.96 MB` (TFLite) / `10.24 MB` (`.h5`) |
| **Improvement** | **`+15.91 pp`** | **`+19.71 pp`** | **`+16.17 pp`** | — |

- **Validation accuracy (MobileNetV2):** `95.47%`
- **Built-in 15-sample smoke check:** `15 / 15` (`100%`) on both Keras and float16 TFLite.
- **System latency (CPU):** **`12.4 ms` average / `11.5 ms` median** per image via TFLite XNNPACK delegate (down from `2,869 ms` eager Keras — **>230× faster**).

### 5.2 Visualization Outputs
All figures are saved under `assets/reports/`:
- [model_comparison.png](assets/reports/model_comparison.png) — Baseline CNN vs. MobileNetV2 bar chart.
- [training_curves.png](assets/reports/training_curves.png) — Accuracy & cross-entropy loss over 35 epochs.
- [confusion_matrix.png](assets/reports/confusion_matrix.png) — Row-normalized 15×15 test confusion matrix.
- [per_class_f1.png](assets/reports/per_class_f1.png) — Per-class F1 scores (`13` of `15` classes > `91%`).
- [gradcam_examples.png](assets/reports/gradcam_examples.png) — Real Grad-CAM attention maps on 6 diverse test leaves.

![Baseline CNN vs MobileNetV2](assets/reports/model_comparison.png)
![MobileNetV2 Grad-CAM Attention Maps](assets/reports/gradcam_examples.png)

---

## 6. Grad-CAM Explainability

`utils/gradcam.py` implements true **Gradient-weighted Class Activation Mapping (Grad-CAM)** using the final spatial convolutional layer (`out_relu`) of the MobileNetV2 backbone:
- Computes exact class-score gradients with `tf.GradientTape` through global average pooling and the trained classification head.
- Maps activations to a smooth jet colormap overlay blended over the original leaf image.
- Integrated interactively in the Streamlit app (`Original` / `Grad-CAM` / `Stress mask`) so growers can verify that predictions focus on actual lesions, rings, or viral mottling rather than the background.

---

## 7. Web Application & Cloud Deployment

Built with **Streamlit** (`app.py`, `app_pages/`, `components/`, `utils/`):
1. **Diagnose leaf:** File upload (`JPG/PNG/WEBP`), mobile camera capture (`st.camera_input`), 15 held-out test samples, real-time `~12 ms` inference, image quality checks, **Grad-CAM** heatmap & stress mask modes, Top-5 ECharts probabilities, tabbed actionable treatment plan (Immediate / Organic / Chemical / Prevention), downloadable `.txt` report, and session scan log.
2. **Model & metrics:** Baseline vs. MobileNetV2 comparison chart, training curves, per-class F1 chart, detailed report table, and interactive confusion matrix heatmap.
3. **Disease library:** Searchable encyclopedia across all 15 conditions plus architecture summary.

**Cloud deployment options:**
- **Streamlit Community Cloud:** Push repo + `model/` + `assets/samples/` to GitHub and deploy `app.py` with `requirements-deploy.txt` (Linux-safe dependencies without Windows-only `pywinpty`).
- **Docker / Render / Cloud Run / HF Spaces:** Single container defined in `Dockerfile` exposing port `8501` with healthcheck.

---

## 8. Limitations & Future Work

- Controlled PlantVillage backgrounds can differ from cluttered field photos; future iterations should incorporate real field imagery (e.g., PlantDoc) and test-time augmentation.
- `Tomato_Early_blight` (`87.0%` F1) and `Tomato__Target_Spot` (`89.3%` F1) are the two most visually similar foliar lesions and could benefit from targeted fine-tuning of upper MobileNetV2 layers.
- Expanding to all 38 PlantVillage classes (apple, corn, grape, peach, etc.) is straightforward by swapping in the full dataset archive.

---

## 9. Project Timeline (Milestones)

| Phase | Deliverable | Status |
| --- | --- | --- |
| Phase 1 | Dataset ingestion, audit & stratified 75/15/10 split | Completed |
| Phase 2 | Baseline CNN benchmark (`79.85%`) & MobileNetV2 transfer learning (`95.76%`) | Completed |
| Phase 3 | Evaluation metrics, confusion matrix, F1 charts & Grad-CAM | Completed |
| Phase 4 | Streamlit web app with camera upload, Grad-CAM & treatment advisory | Completed |
| Phase 5 | Documentation, `.h5`/`.keras`/`.tflite` exports & Docker cloud packaging | Completed |
| Phase 6 | Live public cloud hosting (Streamlit Community Cloud / Docker) | Ready to deploy |

---

## 10. Drive Brief Deliverables Checklist

- [x] Source code (preprocessing, training, evaluation, Grad-CAM, web app)
- [x] Trained models (`.keras`, `.h5`, float16 `.tflite`) stored separately from training scripts
- [x] Baseline CNN vs. transfer learning comparison (>90% accuracy achieved: **95.76%**)
- [x] Interactive Streamlit web app with upload, mobile camera, confidence score, **Grad-CAM**, and actionable recommendations
- [x] Visualization outputs (`training_curves.png`, `confusion_matrix.png`, `per_class_f1.png`, `model_comparison.png`, `gradcam_examples.png`)
- [x] Project report (`PROJECT_REPORT.md`) and usage/deployment docs (`README.md`)
