import importlib.util
from pathlib import Path
from types import SimpleNamespace

from sqlalchemy.dialects import postgresql


MIGRATION_PATH = (
    Path(__file__).resolve().parents[2]
    / "alembic"
    / "versions"
    / "8f3c2a1b9d40_add_document_chunk_full_text_search.py"
)
MIGRATION_SPEC = importlib.util.spec_from_file_location(
    "document_chunk_full_text_search_migration",
    MIGRATION_PATH,
)
assert MIGRATION_SPEC is not None
assert MIGRATION_SPEC.loader is not None
migration = importlib.util.module_from_spec(MIGRATION_SPEC)
MIGRATION_SPEC.loader.exec_module(migration)


def test_full_text_search_migration_upgrade_adds_generated_column_and_gin_index(
    monkeypatch,
):
    operations = []
    monkeypatch.setattr(
        migration,
        "op",
        SimpleNamespace(
            add_column=lambda table, column: operations.append(
                ("add_column", table, column),
            ),
            create_index=lambda *args, **kwargs: operations.append(
                ("create_index", args, kwargs),
            ),
        ),
    )

    migration.upgrade()

    assert len(operations) == 2
    _, table, column = operations[0]
    assert table == "document_chunks"
    assert column.name == "content_tsv"
    assert isinstance(column.type, postgresql.TSVECTOR)
    assert column.computed is not None
    assert str(column.computed.sqltext) == "to_tsvector('english'::regconfig, content)"
    assert column.computed.persisted is True

    operation, args, kwargs = operations[1]
    assert operation == "create_index"
    assert args == (
        "ix_document_chunks_content_tsv",
        "document_chunks",
        ["content_tsv"],
    )
    assert kwargs == {"unique": False, "postgresql_using": "gin"}


def test_full_text_search_migration_downgrade_removes_only_index_and_column(
    monkeypatch,
):
    operations = []
    monkeypatch.setattr(
        migration,
        "op",
        SimpleNamespace(
            drop_index=lambda *args, **kwargs: operations.append(
                ("drop_index", args, kwargs),
            ),
            drop_column=lambda *args, **kwargs: operations.append(
                ("drop_column", args, kwargs),
            ),
        ),
    )

    migration.downgrade()

    assert operations == [
        (
            "drop_index",
            ("ix_document_chunks_content_tsv",),
            {"table_name": "document_chunks"},
        ),
        ("drop_column", ("document_chunks", "content_tsv"), {}),
    ]
