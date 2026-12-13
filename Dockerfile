# Same Python as the training environment (models/metadata.json: python_version)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba \
    PORT=8000

# Hugging Face Spaces run the container as user 1000; use the same user everywhere.
RUN useradd --create-home --uid 1000 app

WORKDIR /app

# Only the run-time dependencies (requirements.txt also has notebooks and tests)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy project files
COPY src/ src/
COPY api/ api/
COPY frontend/ frontend/
# The API reads models/rf_best.joblib (not in git), metadata.json, policy.json (D4 contact
# policy) and model_card.json; config.json is only its fallback threshold when policy.json
# is missing. models/dataset_runs is left out by .dockerignore.
COPY models/ models/

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

# Run API (behind the Hugging Face proxy: trust its X-Forwarded-* headers). exec makes
# uvicorn PID 1, so `docker stop` and the Space restarts reach it and it shuts down cleanly.
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
