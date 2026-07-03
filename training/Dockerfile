# Build context = repo root (so kestrel_contract/ is COPYable alongside training/).
#   docker build -f training/Dockerfile -t kestrel-training .
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY training/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY kestrel_contract /app/kestrel_contract
COPY training /app/training

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# Manual-run job (plan service inventory): triggers one training run and exits.
# Mount /data for parquet input + golden set + drift baseline + (join-mode)
# predictions/labels dumps. In compose this runs behind the `train` profile.
ENTRYPOINT ["python", "-m", "training.train"]
