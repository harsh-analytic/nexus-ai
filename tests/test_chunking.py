
from backend.app.services.chunking_service import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []


def test_short_text_returns_one_chunk():
    assert chunk_text("Hello NEXUS") == ["Hello NEXUS"]


def test_long_text_creates_overlapping_chunks():
    text = "a" * 2500

    chunks = chunk_text(text, chunk_size=1000, overlap=150)

    assert len(chunks) == 3
    assert len(chunks[0]) == 1000
    assert len(chunks[1]) == 1000
    assert len(chunks[2]) == 800
    assert chunks[0][-150:] == chunks[1][:150]
    assert chunks[1][-150:] == chunks[2][:150]


def test_invalid_chunk_settings_raise_error():
    try:
        chunk_text("test", chunk_size=100, overlap=100)
        assert False, "Expected ValueError"
    except ValueError:
        pass
