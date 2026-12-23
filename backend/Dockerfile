FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PM_DATA_DIR=/data \
    PM_ARTIFACTS_DIR=/artifacts

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu \
    && grep -v '^torch==' requirements.txt > /tmp/req.txt \
    && pip install -r /tmp/req.txt

COPY pm_engine ./pm_engine
COPY app ./app
COPY pyproject.toml ./

RUN useradd --create-home appuser && mkdir -p /data /artifacts && chown -R appuser /data /artifacts /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD curl -fs http://localhost:8000/api/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Test image: `docker build --target test -t pm-engine-test backend && docker run --rm pm-engine-test`
FROM base AS test
USER root
RUN grep -v '^-r' requirements-dev.txt > /tmp/dev.txt && pip install -r /tmp/dev.txt
COPY tests ./tests
USER appuser
CMD ["python", "-m", "pytest"]
