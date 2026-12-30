# Build from the servers/ folder:  docker compose up -d --build
FROM python:3.12-slim

# libgomp1 is the OpenMP runtime that xgboost needs
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# CPU build of torch: much smaller, and fine for inference at this scale.
# Installed first so the later requirements do not pull a bigger default build.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# Libraries change rarely, so they come BEFORE the code: editing code rebuilds in seconds.
COPY requirements/ requirements/
RUN pip install -r requirements/base.txt -r requirements/dev.txt -r requirements/ml.txt

COPY app/ app/
COPY scripts/ scripts/
# Not copied on purpose: .env (secrets, given at run time) and models/ (mounted by compose).

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
