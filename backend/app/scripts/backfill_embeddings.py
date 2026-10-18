"""Bounded, resumable embedding backfill command."""

import argparse
import asyncio

from backend.app.core.config import settings
from backend.app.db.database import async_session
from backend.app.services.embedding_service import EmbeddingService


async def run_backfill(batch_size: int, max_batches: int) -> tuple[int, int]:
    processed = 0
    failed = 0

    for _ in range(max_batches):
        async with async_session() as session:
            result = await EmbeddingService(session).embed_pending_chunks(batch_size)

        processed += result.succeeded
        failed += result.failed
        if result.processed == 0 or result.failed:
            break

    return processed, failed


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill pending document chunk embeddings")
    parser.add_argument("--batch-size", type=int, default=settings.embedding_batch_size)
    parser.add_argument("--max-batches", type=int, default=10)
    args = parser.parse_args()

    if args.batch_size <= 0 or args.max_batches <= 0:
        parser.error("--batch-size and --max-batches must be positive")

    processed, failed = asyncio.run(run_backfill(args.batch_size, args.max_batches))
    print(f"embedded={processed} failed={failed}")


if __name__ == "__main__":
    main()
