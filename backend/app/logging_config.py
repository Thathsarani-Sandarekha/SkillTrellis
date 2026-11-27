"""Privacy-conscious request telemetry, emitted to stdout for local use / awslogs."""
from __future__ import annotations
import json
import logging
import sys
from time import perf_counter

logger = logging.getLogger("skilltrellis.requests")


def configure_logging():
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


async def request_telemetry(request, call_next):
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        # Route template only: never log query strings, request bodies, learner IDs, tokens or provider responses.
        route = request.scope.get("route")
        payload = {"event": "http_request", "method": request.method,
                   "route": getattr(route, "path", "unmatched"), "status": status,
                   "duration_ms": round((perf_counter() - start) * 1000, 2)}
        logger.log(logging.ERROR if status >= 500 else logging.INFO, json.dumps(payload))
