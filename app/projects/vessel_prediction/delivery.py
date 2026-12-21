"""Pushes finished predictions to another backend (runs after the response is returned)."""
import logging
import time

import httpx

from .config import get_vessel_settings

logger = logging.getLogger(__name__)


def deliver(payload: dict):
    s = get_vessel_settings()
    headers = {"X-API-Key": s.results_api_key, "Idempotency-Key": payload["requestId"]}
    for attempt in range(1, 4):
        try:
            httpx.post(s.results_url, json=payload, headers=headers, timeout=10).raise_for_status()
            logger.info("Delivered %s", payload["requestId"])
            return
        except httpx.HTTPError as e:
            logger.warning("Delivery %s attempt %d failed: %s", payload["requestId"], attempt, e)
            time.sleep(2 ** attempt)
    logger.error("Gave up delivering %s", payload["requestId"])
