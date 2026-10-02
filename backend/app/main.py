from fastapi import FastAPI

app = FastAPI(
    title="NEXUS API",
    description="AI Operations Intelligence Platform",
    version="0.1.0",
)


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "nexus-api",
        "version": "0.1.0",
    }