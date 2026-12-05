FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    INSIGHTPILOT_DB_PATH=/app/data/ecommerce.db \
    INSIGHTPILOT_RUNS_DIR=/app/runs

WORKDIR /app

# Install dependencies first so this layer is cached across code changes.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY app ./app

RUN useradd --create-home appuser && mkdir -p data runs && chown -R appuser /app
USER appuser

# Bake the demo dataset into the image.
RUN python -m insightpilot.data.generate

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "insightpilot.api:app", "--host", "0.0.0.0", "--port", "8000"]
