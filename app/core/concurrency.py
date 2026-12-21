import threading
from functools import lru_cache, wraps

from app.core.config import get_settings


@lru_cache
def _slots() -> threading.BoundedSemaphore:
    return threading.BoundedSemaphore(get_settings().max_concurrent)


def limited(endpoint):
    """
    Let at most MAX_CONCURRENT requests run the heavy work; the rest wait their turn.
    """
    @wraps(endpoint)
    def wrapper(*args, **kwargs):
        with _slots():
            return endpoint(*args, **kwargs)
    return wrapper
