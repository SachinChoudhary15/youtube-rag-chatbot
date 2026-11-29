



import pytest
from langchain_core.documents import Document

from app.rag.citations import CitationBuilder


@pytest.fixture
def sample_document():
    return Document(
        page_content="RAG combines retrieval with language generation.",
        metadata={
            "youtube_video_id": "abcdefghijk",
            "chunk_index": 2,
            "start_time": 25.0,
            "end_time": 40.0,
            "score": 0.85,
        },
    )


def test_build_citation_with_complete_metadata(sample_document):
    citations = CitationBuilder.build([sample_document])

    assert len(citations) == 1

    citation = citations[0]

    assert citation["source"] == 1
    assert citation["text"] == sample_document.page_content
    assert citation["youtube_video_id"] == "abcdefghijk"
    assert citation["chunk_index"] == 2
    assert citation["start_time"] == 25.0
    assert citation["end_time"] == 40.0
    assert citation["score"] == 0.85
    assert citation["timestamp_url"] == (
        "https://www.youtube.com/watch?v=abcdefghijk&t=25s"
    )


def test_build_citation_without_timestamp():
    document = Document(
        page_content="Sample transcript.",
        metadata={"youtube_video_id": "abcdefghijk"},
    )

    citations = CitationBuilder.build([document])

    assert len(citations) == 1
    assert "timestamp_url" not in citations[0]


@pytest.mark.parametrize(
    "start_time",
    [-1, "25", None, True],
)
def test_build_citation_with_invalid_timestamp(start_time):
    document = Document(
        page_content="Sample transcript.",
        metadata={
            "youtube_video_id": "abcdefghijk",
            "start_time": start_time,
        },
    )

    citations = CitationBuilder.build([document])

    assert "timestamp_url" not in citations[0]


def test_build_citations_with_multiple_documents():
    documents = [
        Document(
            page_content="First transcript chunk.",
            metadata={
                "youtube_video_id": "abcdefghijk",
                "start_time": 10,
            },
        ),
        Document(
            page_content="Second transcript chunk.",
            metadata={
                "youtube_video_id": "abcdefghijk",
                "start_time": 30,
            },
        ),
    ]

    citations = CitationBuilder.build(documents)

    assert len(citations) == 2
    assert citations[0]["source"] == 1
    assert citations[1]["source"] == 2
    assert citations[0]["timestamp_url"].endswith("&t=10s")
    assert citations[1]["timestamp_url"].endswith("&t=30s")


def test_build_citations_with_empty_documents():
    citations = CitationBuilder.build([])

    assert citations == []
