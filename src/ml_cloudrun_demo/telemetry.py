"""Structured application telemetry for Cloud Run."""

import json
import logging
import sys

from threading import Lock
from time import perf_counter


_lock = Lock()
logger = logging.getLogger(__name__)


def elapsed_ms(start: float) -> float:
    return round((perf_counter() - start) * 1000, 3)


def log_event(
    event: str,
    *,
    severity: str = "INFO",
    **fields,
) -> None:
    """Write structured JSON without breaking inference."""

    try:
        record = {
            **fields,
            "severity": severity,
            "event": event,
            "message": event,
        }

        line = json.dumps(record, allow_nan=False)

        with _lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    except Exception:
        try:
            logger.warning("Telemetry output failed")
        except Exception:
            pass