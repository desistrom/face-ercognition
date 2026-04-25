# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# Face Recognition Microservice
# Base: python:3.11-slim (Debian Bookworm)
# ---------------------------------------------------------------------------

FROM python:3.11-slim

# ── System dependencies required by OpenCV / TensorFlow ──────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Non-root user for security ────────────────────────────────────────────────
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /home/appuser/service

# ── Python dependencies (layer cached unless requirements.txt changes) ────────
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# ── Application code ──────────────────────────────────────────────────────────
COPY app/ ./app/

# Switch to non-root
RUN chown -R appuser:appuser /home/appuser/service
USER appuser

# DeepFace downloads model weights on first use; pre-warm during build so the
# container starts instantly and never needs outbound internet at runtime.
# The weights are stored in ~/.deepface inside the appuser home.
RUN python - <<'EOF'
import os
model_name = os.getenv("MODEL_NAME", "Facenet512")
from deepface import DeepFace
DeepFace.build_model(model_name)
print(f"[build] Model {model_name} pre-warmed successfully.", flush=True)
EOF

# ── Runtime configuration ─────────────────────────────────────────────────────
ENV PORT=5000 \
    MODEL_NAME=Facenet512 \
    DETECTOR_BACKEND=opencv \
    LOG_LEVEL=INFO \
    # Suppress TensorFlow info/warning logs
    TF_CPP_MIN_LOG_LEVEL=2

EXPOSE 5000

# Uvicorn: 1 worker is intentional — DeepFace is stateful (model in memory).
# Scale horizontally via docker-compose replicas or Kubernetes pods instead.
CMD ["sh", "-c", \
     "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --timeout-keep-alive 10"]
