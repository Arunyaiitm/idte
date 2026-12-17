# Isolated environment for the Issue #8 event-coreference benchmark.
# CPU-only: Docker Desktop on macOS has no GPU passthrough.
FROM python:3.10.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/bench/data/benchmarks/hf_cache TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends git unzip time \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.1.2 -r /tmp/requirements.txt \
    && pip freeze > /opt/pip-freeze.txt

WORKDIR /bench
