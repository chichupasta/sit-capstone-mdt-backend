"""
Entry point:  uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1 --env-file .env

A project is a folder in app/projects/ with an __init__.py that provides:
    router            (required)  APIRouter
    PREFIX            (optional)  URL prefix, default "/<folder name>"
    legacy_router     (optional)  routes under their OLD URLs, kept until clients have moved
    startup(app)      (optional)  load models etc.; may return a dict that /health shows
    shutdown(app)     (optional)
Which projects run is decided by ENABLED_PROJECTS, so one image can serve one or many projects.
"""
import importlib
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from app.api import health
from app.core.config import get_settings
from app.core.errors import AppError
from app.core.logging import request_id_var, setup_logging
from app.db.postgres import Database


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level)
    log = logging.getLogger("app")
    if not settings.api_key:
        log.warning("API_KEY is not set: anyone who can reach this port can use the API.")

    modules = {n: importlib.import_module(f"app.projects.{n}") for n in settings.project_names}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.projects = {}
        for name, mod in modules.items():
            log.info("Starting project %s", name)
            info = mod.startup(app) if hasattr(mod, "startup") else None
            app.state.projects[name] = {"status": "ready", **(info or {})}
        log.info("All projects ready.")
        yield
        for mod in reversed(list(modules.values())):
            if hasattr(mod, "shutdown"):
                mod.shutdown(app)
        Database.close_all()

    app = FastAPI(title="Digital Twin backend", version=settings.app_version, lifespan=lifespan)

    async def log_legacy(request: Request):
        log.info("Legacy URL used: %s", request.url.path)

    app.include_router(health.router)
    for name, mod in modules.items():
        app.include_router(mod.router, prefix=getattr(mod, "PREFIX", f"/{name}"))
        legacy = getattr(mod, "legacy_router", None)
        if legacy is not None and settings.legacy_routes:
            app.include_router(legacy, dependencies=[Depends(log_legacy)])

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = rid
        token = request_id_var.set(rid)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        return response

    def _error(request: Request, status: int, detail: str):
        rid = getattr(request.state, "request_id", "-")
        return JSONResponse({"detail": detail, "requestId": rid}, status, headers={"X-Request-ID": rid})

    @app.exception_handler(AppError)
    async def app_error(request: Request, exc: AppError):
        return _error(request, exc.status_code, exc.detail)

    @app.exception_handler(TimeoutError)
    async def busy(request: Request, exc: TimeoutError):
        return _error(request, 503, "Server busy, try again.")

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        log.error("Unhandled error on %s", request.url.path, exc_info=exc)
        return _error(request, 500, "Internal server error. Give the requestId to whoever runs the server.")

    return app


app = create_app()
