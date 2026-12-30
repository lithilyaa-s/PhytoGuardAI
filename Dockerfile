FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KERAS_HOME=/app/.keras_cache \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501

WORKDIR /app

# Install runtime dependencies
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Copy app code and trained model artifacts
COPY .streamlit .streamlit
COPY app.py .
COPY app_pages app_pages
COPY components components
COPY utils utils
COPY assets assets
COPY model/plant_disease_model.keras model/plant_disease_model.keras
COPY model/plant_disease_model.tflite model/plant_disease_model.tflite
COPY model/class_names.json model/class_names.json
COPY model/metrics.json model/metrics.json

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
