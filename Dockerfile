FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.22 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Pre-download the FastEmbed model so container startup requires no outbound download.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/app/.nexus-model-cache')"

COPY alembic.ini ./
COPY backend ./backend
COPY scripts ./scripts
COPY evaluation ./evaluation

RUN useradd --create-home --shell /usr/sbin/nologin nexus \
    && chown -R nexus:nexus /app

USER nexus

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD ["python", "-c", "import os,urllib.request,sys; p=os.getenv('PORT','8000'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=4).status == 200 else 1)"]

CMD ["sh", "-c", "echo '[startup] running alembic upgrade head' && alembic upgrade head && echo '[startup] alembic upgrade complete; starting uvicorn' && exec uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers"]
