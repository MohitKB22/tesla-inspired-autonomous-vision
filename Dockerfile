# Convenience entrypoint so `docker build .` at the repository root produces the
# backend image. The real definitions live in docker/ - see:
#
#   docker/Dockerfile.backend    API + perception pipeline
#   docker/Dockerfile.frontend   dashboard served by nginx
#
# Build explicitly with:
#   docker build -f docker/Dockerfile.backend -t avp-backend .
#   docker build -f docker/Dockerfile.frontend -t avp-frontend .
#
# Or bring up the whole stack with `docker compose up -d`.
#
# Research / Simulation Only - Not for Real-World Driving.

# syntax=docker/dockerfile:1

# Mirrors docker/Dockerfile.backend so a bare `docker build .` still works.
# Keep the two in sync; CI builds both.
FROM python:3.11-slim-bookworm AS builder

ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --upgrade pip setuptools wheel \
    && pip install \
        "numpy>=1.24,<3.0" \
        "opencv-python-headless>=4.8,<5.0" \
        "fastapi>=0.110,<1.0" \
        "uvicorn[standard]>=0.27,<1.0" \
        "pydantic>=2.5,<3.0" \
        "pydantic-settings>=2.1,<3.0" \
        "python-multipart>=0.0.9,<1.0" \
        "websockets>=12.0,<16.0" \
        "PyYAML>=6.0,<7.0"

FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app:/app/apps/backend" \
    AVP_INFERENCE_MODE=classical \
    AVP_UPLOAD_DIR=/data/uploads \
    AVP_MODEL_DIR=/data/models

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

RUN groupadd --system --gid 10001 avp \
    && useradd --system --uid 10001 --gid avp --create-home --home-dir /home/avp avp

WORKDIR /app
COPY --chown=avp:avp ml/ ./ml/
COPY --chown=avp:avp inference/ ./inference/
COPY --chown=avp:avp evaluation/ ./evaluation/
COPY --chown=avp:avp datasets/ ./datasets/
COPY --chown=avp:avp configs/ ./configs/
COPY --chown=avp:avp scripts/ ./scripts/
COPY --chown=avp:avp apps/backend/ ./apps/backend/
COPY --chown=avp:avp pyproject.toml README.md LICENSE ./

RUN mkdir -p /data/uploads /data/models && chown -R avp:avp /data /app/datasets
USER avp
RUN python scripts/make_sample_video.py || true

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--app-dir", "/app/apps/backend", "--workers", "1", "--no-access-log"]
