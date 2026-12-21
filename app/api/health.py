from fastapi import APIRouter, Depends, HTTPException, Request

from app.core.config    import get_settings
from app.core.security  import require_key
from app.db.postgres    import Database

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(request: Request):
    return {"status": "ok", "version": get_settings().app_version,
            "projects": getattr(request.app.state, "projects", {})}


@router.get("/health/ready")
async def ready(request: Request):
    started = getattr(request.app.state, "projects", None)
    if started is None or any(p not in started for p in get_settings().project_names):
        raise HTTPException(503, "Still starting.")
    return {"status": "ready"}


@router.get("/health/db", dependencies=[Depends(require_key)])
def health_db():
    try:
        with Database().cursor() as (conn, cur):
            cur.execute("SELECT 1")
            cur.fetchone()
        return {"status": "ok", "database": "reachable"}
    except Exception:
        raise HTTPException(503, "Database unreachable, see server log.")
