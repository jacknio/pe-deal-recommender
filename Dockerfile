FROM python:3.11-slim

WORKDIR /app

# System deps: gcc for lightgbm wheel fallbacks; curl for healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python deps first so repo changes don't bust the layer cache. The Render
# image intentionally skips TT-text training/runtime packages so the free
# instance can build and boot within its resource limits.
COPY requirements-render.txt requirements-render.txt
RUN pip install --no-cache-dir -r requirements-render.txt

COPY backend backend
COPY web web
COPY configs configs

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
ENV PE_DISABLE_SCORE_CACHE=1
ENV PE_DISABLE_TT_TEXT=1
EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT:-10000}/api/profiles" > /dev/null || exit 1

CMD uvicorn web.render_app:app --host 0.0.0.0 --port "${PORT:-10000}"
