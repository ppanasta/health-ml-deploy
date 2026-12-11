# syntax=docker/dockerfile:1

# ---- build stage: install dependencies into an isolated venv ----
FROM python:3.13-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt .
RUN pip install -r requirements.txt

# ---- runtime stage: only the venv, the code and the trained model ----
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    MODEL_DIR=/app/models
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY src/ src/
# The model is produced by the CI training job (python -m ml_service.train)
# and baked into the image: one immutable image = one code + model version.
COPY models/ models/

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER 10001

EXPOSE 8000
# One worker per container; scale horizontally with Kubernetes replicas/HPA.
CMD ["uvicorn", "ml_service.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
