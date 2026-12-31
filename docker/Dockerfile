# API image: CPU-only inference with ONNX Runtime (no PyTorch, no MLflow).
# Build from the repository root:
#   docker build -f docker/Dockerfile -t draw4ai-api .
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ api/

RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
# Workers: uvicorn reads WEB_CONCURRENCY (default 1; one per vCPU is a good start).
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
