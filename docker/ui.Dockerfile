# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /bin/uv

ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0

COPY pyproject.toml uv.lock README.md ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups \
    --group ui --no-install-project


FROM python:3.12-slim

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    PORT=8501 \
    API_URL=http://api:8080

COPY --from=builder /app/.venv /app/.venv
COPY src/ml_cloudrun_demo/ui.py /app/ui.py

COPY src/ml_cloudrun_demo/__init__.py \
     src/ml_cloudrun_demo/ui_auth.py \
     src/ml_cloudrun_demo/firebase_client.py \
     /app/ml_cloudrun_demo/

ENV PYTHONPATH=/app

USER 10001:10001

EXPOSE 8501

CMD ["sh", "-c", "exec streamlit run ui.py --server.address=0.0.0.0 --server.port=${PORT} --server.headless=true"]