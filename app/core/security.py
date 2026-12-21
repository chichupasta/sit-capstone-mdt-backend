import secrets
from typing import Optional

from fastapi import Header, HTTPException

from app.core.config import get_settings


def require_key(x_api_key: Optional[str] = Header(default=None)):
    key = get_settings().api_key

    print("Configured API key exists:", bool(key))
    print("Received API key exists:", bool(x_api_key))

    if key and not secrets.compare_digest((x_api_key or "").encode(), key.encode()):
        raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key header.")
