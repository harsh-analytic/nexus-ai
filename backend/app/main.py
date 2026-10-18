from fastapi import FastAPI

from backend.app.db.database import test_database_connection
from backend.app.api.auth import router as auth_router
from backend.app.api.documents import router as documents_router

app = FastAPI(
    title="NEXUS API",
    description="AI Operations Intelligence Platform",
    version="0.1.0",
)

from backend.app.api.auth import router as auth_router
from backend.app.api.answers import router as answers_router
from backend.app.api.search import router as search_router
app.include_router(auth_router)
app.include_router(documents_router)
app.include_router(search_router)
app.include_router(answers_router)

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "nexus-api",
        "version": "0.1.0",
    }


@app.get("/health/database")
async def database_health_check():
    result = await test_database_connection()

    return {
        "database": "connected",
        "test_result": result,
    }
