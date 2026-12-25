import logging
import re
import time
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.answers import router as answers_router
from backend.app.api.auth import router as auth_router
from backend.app.api.documents import router as documents_router
from backend.app.api.search import router as search_router
from backend.app.core.config import settings
from backend.app.db.database import test_database_connection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("nexus")

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9-]{1,64}$")

APP_VERSION = "1.0.0"

app = FastAPI(
    title="NEXUS API",
    description="Grounded Document Intelligence & Hybrid RAG Platform",
    version=APP_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    incoming_id = request.headers.get("X-Request-ID", "")
    request_id = incoming_id if _REQUEST_ID_PATTERN.match(incoming_id) else uuid4().hex
    request.state.request_id = request_id

    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.exception(
            "method=%s path=%s status=500 duration_ms=%.2f request_id=%s",
            request.method,
            request.url.path,
            elapsed_ms,
            request_id,
        )
        response = JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error",
                "request_id": request_id,
            },
        )
    else:
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "method=%s path=%s status=%d duration_ms=%.2f request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
        )

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", uuid4().hex)
    logger.exception("unhandled_exception request_id=%s", request_id, exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "request_id": request_id,
        },
        headers={
            "X-Request-ID": request_id,
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store",
        },
    )


app.include_router(auth_router)
app.include_router(documents_router)
app.include_router(search_router)
app.include_router(answers_router)


async def _database_is_ready() -> bool:
    try:
        await test_database_connection()
        return True
    except Exception:
        logger.warning("database_health_check_failed")
        return False


@app.get("/health")
async def health_check():
    db_ok = await _database_is_ready()
    payload = {
        "status": "ok" if db_ok else "degraded",
        "service": "nexus-api",
        "version": APP_VERSION,
        "database": "ok" if db_ok else "unavailable",
        "models": {
            "embedding": settings.embedding_model,
            "generation": settings.active_generation_model,
            "provider": settings.active_llm_provider,
        },
    }
    return JSONResponse(status_code=200 if db_ok else 503, content=payload)


@app.get("/health/database")
async def database_health_check():
    db_ok = await _database_is_ready()
    payload = {
        "database": "ok" if db_ok else "unavailable",
    }
    return JSONResponse(status_code=200 if db_ok else 503, content=payload)
