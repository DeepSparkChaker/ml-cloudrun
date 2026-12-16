
# syntax=docker/dockerfile:1

# ============================================================
# Builder: only locked business runtime dependencies
# ============================================================

FROM python:3.12-slim AS builder

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /bin/uv

ENV UV_PYTHON_DOWNLOADS=0 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

COPY pyproject.toml uv.lock README.md ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --only-group business


# ============================================================
# Runtime: lightweight business service
# ============================================================

FROM python:3.12-slim AS runtime

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

# Copy business dependencies only
COPY --from=builder /app/.venv /app/.venv

# Copy business modules only
COPY src/ml_cloudrun_demo/__init__.py \
     src/ml_cloudrun_demo/business_api.py \
     src/ml_cloudrun_demo/business_actions.py \
     src/ml_cloudrun_demo/business_events.py \
     src/ml_cloudrun_demo/business_snapshots.py \
     src/ml_cloudrun_demo/business_store.py \
     src/ml_cloudrun_demo/business_recovery.py \
     src/ml_cloudrun_demo/access_limits.py \
     src/ml_cloudrun_demo/auth.py \
     src/ml_cloudrun_demo/data_contract.py \
     src/ml_cloudrun_demo/events.py \
     src/ml_cloudrun_demo/publisher.py \
     src/ml_cloudrun_demo/telemetry.py \
     /app/ml_cloudrun_demo/

# Non-root runtime user
RUN useradd --system --uid 10001 app

USER 10001

EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn ml_cloudrun_demo.business_api:app --host 0.0.0.0 --port ${PORT}"]