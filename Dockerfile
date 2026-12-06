# syntax=docker/dockerfile:1
ARG PYTHON_IMAGE=python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
FROM ${PYTHON_IMAGE} AS builder
WORKDIR /build
COPY requirements.txt ./
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --only-binary=:all: --require-hashes -r requirements.txt \
    && /opt/venv/bin/pip uninstall -y pip setuptools
COPY model.lock.json ./
COPY scripts/download_model.py ./scripts/download_model.py
RUN python scripts/download_model.py

FROM ${PYTHON_IMAGE} AS runtime
# Package managers and their vendored/test dependencies are build-time only.
RUN /usr/local/bin/python -m pip uninstall -y pip setuptools wheel packaging
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1
WORKDIR /service
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /build/models /service/models
COPY model.lock.json THIRD_PARTY_NOTICES.md ./
COPY app ./app
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v2/health/ready', timeout=2).close()"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4", "--no-access-log"]
