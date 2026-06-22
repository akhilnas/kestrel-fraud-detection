FROM python:3.11-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY . /app/producer

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

EXPOSE 9100

ENTRYPOINT ["python", "-m", "producer.generator"]
