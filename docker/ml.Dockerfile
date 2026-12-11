
# syntax=docker/dockerfile:1

# ============================================================
# Builder
# ============================================================

FROM python:3.12-slim AS builder

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /bin/uv

ENV UV_PYTHON_DOWNLOADS=0 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

# Install API dependencies first for better caching
COPY pyproject.toml uv.lock README.md ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups \
    --group api --no-install-project

# Install application
COPY src/ ./src/

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups \
    --group api --no-editable


# ============================================================
# Runtime
# ============================================================

FROM python:3.12-slim AS runtime

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/artifacts/baseline_v1.joblib \
    MODEL_VERSION=baseline-v1 \
    PORT=8080

# Native ML runtime dependency
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed application and dependencies
COPY --from=builder /app/.venv /app/.venv

# Copy trained model and SHAP background
COPY artifacts/baseline_v1.joblib ./artifacts/
COPY artifacts/baseline_v1.reference.json ./artifacts/

# Non-root runtime user
RUN useradd --system --uid 10001 app

USER 10001

EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn ml_cloudrun_demo.inference_api:app --host 0.0.0.0 --port ${PORT}"]
