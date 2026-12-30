# PhytoGuard AI

An end-to-end, mobile-friendly **plant disease detection web app** powered by a **MobileNetV2** transfer-learning CNN trained on the [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) (`emmarex/plantdisease` on Kaggle). Upload or snap a leaf photo in real time to get the predicted condition, confidence breakdown, optional yellow/brown stress-area highlighting, and actionable agronomic recommendations.

## Key results

Evaluated on the held-out PlantVillage **test split** (`2,074` images never seen during training or early stopping):

| Metric | Value |
| --- | --- |
| **Test accuracy** | **95.76%** (exceeds >90% target) |
| **Validation accuracy** | **95.47%** |
| **Test macro F1** | **95.56%** |
| **Test weighted F1** | **95.78%** |
| **Classes covered** | 15 (bell pepper, potato, tomato) |
| **Dataset size** | 20,638 verified RGB images (`15,475` train / `3,089` val / `2,074` test) |
| **Keras model size** | `13.01 MB` (`model/plant_disease_model.keras`) |
| **HDF5 model size** | `10.24 MB` (`model/plant_disease_model.h5`) |
| **Float16 TFLite size** | `4.96 MB` (`model/plant_disease_model.tflite`) |
| **Real-time inference** | **~12 ms / image** on CPU via TFLite float16 + XNNPACK delegate |
| **Baseline CNN (scratch)** | `79.85%` test accuracy (`75.85%` macro F1) — **+15.91 pp** gain via transfer learning |

See the full methodology, comparison, and saved figures in [PROJECT_REPORT.md](PROJECT_REPORT.md).

## Features

- **Real-time leaf screening (`Diagnose leaf`):** Upload an image (`JPG`/`JPEG`/`PNG`/`WEBP`), snap one directly from a mobile/desktop camera (`st.camera_input`), or test one of 15 built-in held-out sample leaves.
- **Actionable agronomic guidance:** Every prediction includes immediate containment actions, key visual symptoms to double-check, organic/biological options, targeted fungicide/bactericide notes, and prevention habits.
- **Visual inspection helpers:** Real **Grad-CAM** attention heatmaps (`Original` / `Grad-CAM` / `Stress mask`), image quality checks (resolution, lighting, blur, foliage coverage), Top-5 probability ECharts bar chart, session scan history, and downloadable `.txt` diagnostic reports.
- **Model & dataset dashboard (`Model & metrics`):** Interactive ECharts training/validation accuracy & loss curves, per-class F1 scores, detailed classification report table, and row-normalized confusion matrix heatmap.
- **Disease encyclopedia (`Disease library`):** Searchable, filterable reference cards for all 15 supported conditions.
- **Dual light/dark theme:** Botanical theme configured natively in `.streamlit/config.toml`.

## Supported classes (15)

- **Bell pepper:** Bacterial spot, Healthy
- **Potato:** Early blight, Late blight, Healthy
- **Tomato:** Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Two-spotted spider mite, Target spot, Yellow leaf curl virus (TYLCV), Mosaic virus (ToMV), Healthy

## Project structure

```text
PhytoGuardAI/
├── app.py                          # Multipage Streamlit entrypoint (st.navigation)
├── app_pages/
│   ├── diagnose.py                 # Real-time leaf scanner & session history
│   ├── model_insights.py           # Metrics, training curves & confusion matrix
│   └── library.py                  # Disease encyclopedia & architecture docs
├── components/
│   ├── hero.py                     # Header & live model status badges
│   ├── uploader.py                 # File upload, camera capture & demo samples
│   ├── prediction.py               # Diagnosis card, overlay, ECharts & report export
│   ├── recommendation.py           # Tabbed immediate/organic/chemical/prevention plan
│   └── about.py                    # Searchable catalog & project overview
├── utils/
│   ├── classes.py                  # 15-class agronomic metadata & recommendations
│   ├── preprocess.py               # EXIF-safe loader, MobileNetV2 scaling & quality checks
│   └── model_loader.py             # Cached TFLite/Keras runner (thread-safe)
├── scripts/
│   ├── prepare_data.py             # Extracts archive.zip into stratified 75/15/10 splits
│   └── train_model.py              # MobileNetV2 transfer learning & artifact exporter
├── notebook/
│   └── PlantDiseaseTraining.ipynb  # Reproducible training notebook
├── model/
│   ├── plant_disease_model.keras   # End-to-end Keras model (13.01 MB)
│   ├── plant_disease_model.tflite  # Float16 TFLite model (4.96 MB)
│   ├── class_names.json
│   ├── metrics.json
│   └── training_history.csv
├── assets/samples/                 # 15 held-out test sample images
├── .streamlit/config.toml          # Dual light/dark theme config
├── requirements-deploy.txt         # Slim Linux-safe cloud dependencies
├── Dockerfile                      # Production container for Render / HF Spaces / Cloud Run
└── requirements.txt                # Full local Windows environment freeze
```

## Quick start (local)

1. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Run the web app:
   ```powershell
   streamlit run app.py
   ```
3. Open the printed URL (default `http://localhost:8501`) on desktop or a phone on the same Wi-Fi network.

### Reproducing dataset preparation & training

1. Download the dataset archive from Kaggle (`emmarex/plantdisease`) and place it at `data/raw/archive.zip`.
2. Extract and build reproducible stratified splits (`75/15/10`, seed `42`):
   ```powershell
   python scripts/prepare_data.py
   ```
3. Train and export the MobileNetV2 model, metrics, and quantized TFLite bundle:
   ```powershell
   python scripts/train_model.py
   ```

## Cloud deployment

> **Tip:** Use `requirements-deploy.txt` (not the Windows-frozen `requirements.txt`, which contains `pywinpty`) when deploying to Linux cloud platforms.

### Option A — Streamlit Community Cloud (fastest, free)
1. Push this repository (including `model/plant_disease_model.tflite`, `model/class_names.json`, `model/metrics.json`, and `assets/samples/`) to GitHub.
   *(Large `data/raw/` and `data/processed/{train,val,test}/` folders are already excluded by `.gitignore`.)*
2. Visit [share.streamlit.io](https://share.streamlit.io), select your repository, set **Main file path** to `app.py`, and rename `requirements-deploy.txt` to `requirements.txt` (or install from `requirements-deploy.txt`).
3. Click **Deploy** — the live HTTPS URL works seamlessly on both desktop and mobile cameras (`st.camera_input` requires HTTPS on mobile browsers).

### Option B — Docker (Render / Google Cloud Run / Hugging Face Spaces)
```bash
docker build -t phytoguard-ai .
docker run -p 8501:8501 phytoguard-ai
```

## Disclaimer

PhytoGuard AI is intended for educational use and early visual screening. Confirm severe or rapidly spreading crop outbreaks (such as late blight or viral diseases) with your local agricultural extension service, and always follow registered product labels and pre-harvest intervals before applying treatments.
