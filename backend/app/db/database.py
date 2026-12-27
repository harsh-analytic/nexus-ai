from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from backend.app.core.config import settings


connect_args = (
    {"timeout": 15, "command_timeout": 30}
    if settings.database_url.startswith("postgresql+asyncpg://")
    else {}
)

engine = create_async_engine(
    settings.database_url,
    echo=settings.database_echo,
    pool_pre_ping=True,
    pool_recycle=300,
    connect_args=connect_args,
)

async_session = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    pass


async def get_db():
    async with async_session() as session:
        yield session


async def test_database_connection():
    async with engine.connect() as connection:
        result = await connection.execute(text("SELECT 1"))
        return result.scalar()
