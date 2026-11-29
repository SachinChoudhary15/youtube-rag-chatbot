



from unittest.mock import patch

import pytest

from langchain_core.documents import Document

from app.ingestion.chunking import split_transcript_into_chunks


@pytest.fixture
def sample_transcript():
    return [
        {
            "text": "Python is a programming language.",
            "start": 0.0,
            "duration": 3.0,
            "end": 3.0,
        },
        {
            "text": "It is widely used in machine learning.",
            "start": 3.0,
            "duration": 4.0,
            "end": 7.0,
        },
        {
            "text": "Python is also used for data science.",
            "start": 7.0,
            "duration": 4.0,
            "end": 11.0,
        },
    ]


def test_split_transcript_into_chunks(sample_transcript):
    result = split_transcript_into_chunks(sample_transcript)

    assert len(result) >= 1
    assert all(isinstance(chunk, Document) for chunk in result)


def test_chunk_content(sample_transcript):
    result = split_transcript_into_chunks(sample_transcript)

    combined_content = " ".join(
        chunk.page_content for chunk in result
    )

    assert "Python is a programming language." in combined_content
    assert "machine learning" in combined_content


def test_chunk_metadata(sample_transcript):
    result = split_transcript_into_chunks(sample_transcript)

    for index, chunk in enumerate(result):
        assert chunk.metadata["chunk_index"] == index
        assert "start_time" in chunk.metadata
        assert "end_time" in chunk.metadata
        assert "start_char" in chunk.metadata
        assert "end_char" in chunk.metadata


def test_timestamp_preservation(sample_transcript):
    result = split_transcript_into_chunks(sample_transcript)

    assert result[0].metadata["start_time"] == 0.0
    assert result[-1].metadata["end_time"] == 11.0


def test_empty_transcript():
    result = split_transcript_into_chunks([])

    assert result == []


def test_empty_text_segments():
    transcript = [
        {
            "text": "   ",
            "start": 0.0,
            "duration": 2.0,
            "end": 2.0,
        }
    ]

    result = split_transcript_into_chunks(transcript)

    assert result == []


def test_missing_timestamp():
    transcript = [
        {
            "text": "Python is amazing.",
        }
    ]

    with pytest.raises(ValueError, match="must contain start and end timestamps"):
        split_transcript_into_chunks(transcript)


def test_invalid_chunk_overlap(sample_transcript):
    with patch(
        "app.ingestion.chunking.settings.CHUNK_OVERLAP",
        1000,
    ):
        with patch(
            "app.ingestion.chunking.settings.CHUNK_SIZE",
            1000,
        ):
            with pytest.raises(
                ValueError,
                match="CHUNK_OVERLAP must be smaller",
            ):
                split_transcript_into_chunks(sample_transcript)
