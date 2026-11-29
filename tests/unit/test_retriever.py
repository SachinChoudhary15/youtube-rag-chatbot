
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from app.rag.retriever import VideoRetriever


@pytest.fixture
def mock_repository():
    return MagicMock()


@pytest.fixture
def retriever(mock_repository):
    return VideoRetriever(vector_repository=mock_repository)


@pytest.fixture
def sample_documents():
    return [
        Document(
            page_content="Machine learning enables computers to learn from data.",
            metadata={
                "video_id": 15,
                "user_id": 7,
                "chunk_index": 0,
                "score": 0.92,
            },
        ),
        Document(
            page_content="Deep learning uses multilayer neural networks.",
            metadata={
                "video_id": 15,
                "user_id": 7,
                "chunk_index": 1,
                "score": 0.85,
            },
        ),
    ]


def test_retrieve_success(
    retriever,
    mock_repository,
    sample_documents,
):
    mock_repository.search_similar_chunks.return_value = sample_documents

    results = retriever.retrieve(
        query="What is machine learning?",
        video_id=15,
        user_id=7,
        top_k=5,
    )

    assert results == sample_documents

    mock_repository.search_similar_chunks.assert_called_once_with(
        query="What is machine learning?",
        video_id=15,
        user_id=7,
        top_k=5,
    )


def test_retrieve_strips_query_whitespace(
    retriever,
    mock_repository,
    sample_documents,
):
    mock_repository.search_similar_chunks.return_value = sample_documents

    results = retriever.retrieve(
        query="  What is machine learning?  ",
        video_id=15,
        user_id=7,
    )

    assert results == sample_documents

    mock_repository.search_similar_chunks.assert_called_once_with(
        query="What is machine learning?",
        video_id=15,
        user_id=7,
        top_k=None,
    )


@pytest.mark.parametrize(
    "video_id",
    [None, 0, -1, True, False, "15", 15.5],
)
def test_retrieve_invalid_video_id(retriever, mock_repository, video_id):
    with pytest.raises(ValueError, match="video_id"):
        retriever.retrieve(
            query="What is machine learning?",
            video_id=video_id,
            user_id=7,
        )

    mock_repository.search_similar_chunks.assert_not_called()

@pytest.mark.parametrize(
    "query",
    ["", "   ", None, 123],
)
def test_retrieve_invalid_query(retriever, mock_repository, query):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        retriever.retrieve(
            query=query,
            video_id=15,
            user_id=7,
        )

    mock_repository.search_similar_chunks.assert_not_called()


@pytest.mark.parametrize(
    "user_id",
    [None, 0, -1, True, False, "7", 7.5],
)
def test_retrieve_invalid_user_id(
    retriever,
    mock_repository,
    user_id,
):
    with pytest.raises(ValueError, match="user_id"):
        retriever.retrieve(
            query="What is machine learning?",
            video_id=15,
            user_id=user_id,
        )

    mock_repository.search_similar_chunks.assert_not_called()


def test_retrieve_returns_empty_list(
    retriever,
    mock_repository,
):
    mock_repository.search_similar_chunks.return_value = []

    results = retriever.retrieve(
        query="Question not found in video",
        video_id=15,
        user_id=7,
    )

    assert results == []

    mock_repository.search_similar_chunks.assert_called_once_with(
        query="Question not found in video",
        video_id=15,
        user_id=7,
        top_k=None,
    )


def test_retrieve_propagates_repository_error(
    retriever,
    mock_repository,
):
    mock_repository.search_similar_chunks.side_effect = RuntimeError(
        "Qdrant connection failed"
    )

    with pytest.raises(RuntimeError, match="Qdrant connection failed"):
        retriever.retrieve(
            query="What is machine learning?",
            video_id=15,
            user_id=7,
        )
