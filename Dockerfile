# One image, two roles: the API (default) and the worker (override CMD).
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY agent ./agent
COPY api ./api
COPY worker ./worker
COPY mcp_server.py .

# Never run as root in production.
RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000 9100
# --timeout-graceful-shutdown lets in-flight requests finish after SIGTERM.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2", "--timeout-graceful-shutdown", "20"]
