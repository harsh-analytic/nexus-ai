from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy.dialects import postgresql

from backend.app.services.semantic_search_service import SemanticSearchService


class FakeResult:
    def __init__(self, rows):
        self.rows = rows

    def all(self):
        return self.rows


class FakeSession:
    def __init__(self, rows):
        self.rows = rows
        self.statement = None

    async def execute(self, statement):
        self.statement = statement
        return FakeResult(self.rows)


@pytest.mark.asyncio
async def test_keyword_search_uses_owner_scoped_ranked_query_and_candidate_limit():
    owner_id = uuid4()
    chunk_id = uuid4()
    row = SimpleNamespace(
        document_id=uuid4(),
        filename="incident.txt",
        id=chunk_id,
        content="incident response procedures",
        rank=0.75,
    )
    session = FakeSession([row])

    matches = await SemanticSearchService(session).search_keyword(
        owner_id=owner_id,
        query=" incident response ",
    )

    assert len(matches) == 1
    assert matches[0].chunk_id == chunk_id
    assert matches[0].rank == 0.75

    compiled = session.statement.compile(dialect=postgresql.dialect())
    sql = str(compiled)
    assert "plainto_tsquery" in sql
    assert "ts_rank_cd" in sql
    assert "document_chunks.content_tsv @@ plainto_tsquery" in sql
    assert "documents.owner_id" in sql
    assert "ORDER BY rank DESC, document_chunks.id ASC" in sql
    assert compiled.params["param_1"] == 20
    assert owner_id in compiled.params.values()


@pytest.mark.asyncio
async def test_keyword_search_returns_empty_list_when_no_rows_match():
    session = FakeSession([])

    matches = await SemanticSearchService(session).search_keyword(
        owner_id=uuid4(),
        query="unmatchedterm",
    )

    assert matches == []


@pytest.mark.asyncio
async def test_keyword_search_rejects_blank_query_before_database_access():
    session = FakeSession([])

    with pytest.raises(ValueError, match="query must not be blank"):
        await SemanticSearchService(session).search_keyword(
            owner_id=uuid4(),
            query="  ",
        )

    assert session.statement is None
