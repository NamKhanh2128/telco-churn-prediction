# Same Python as the training environment (models/metadata.json: python_version)
FROM python:3.13-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY src/ src/
COPY api/ api/
COPY frontend/ frontend/
# The API reads models/rf_best.joblib (not in git), metadata.json and policy.json (D4 contact
# policy); config.json is only its fallback threshold when policy.json is missing.
COPY models/ models/

# Expose port
EXPOSE 8000

# Run API
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}
