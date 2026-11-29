
import uuid

import pytest
from langchain_core.documents import Document

from app.rag.retriever import VideoRetriever
from app.vectorstore.qdrant_client import create_collection
from app.vectorstore.repository import VectorRepository


@pytest.fixture
def integration_video_id():
    return 900000 + uuid.uuid4().int % 900000


@pytest.fixture
def integration_user_id():
    return 700000 + uuid.uuid4().int % 200000


@pytest.fixture
def another_integration_user_id(integration_user_id):
    another_id = integration_user_id + 1
    return another_id


@pytest.fixture
def sample_documents():
    return [
        Document(
            page_content=(
                "Machine learning enables computers to learn patterns "
                "from data using algorithms."
            ),
            metadata={
                "chunk_index": 0,
                "start_time": 0.0,
                "end_time": 10.0,
            },
        ),
        Document(
            page_content=(
                "Deep learning uses artificial neural networks "
                "with multiple hidden layers."
            ),
            metadata={
                "chunk_index": 1,
                "start_time": 10.0,
                "end_time": 20.0,
            },
        ),
        Document(
            page_content=(
                "Supervised learning trains models using labeled data "
                "for classification and regression."
            ),
            metadata={
                "chunk_index": 2,
                "start_time": 20.0,
                "end_time": 30.0,
            },
        ),
    ]


@pytest.fixture
def repository():
    create_collection()
    return VectorRepository()


def test_real_video_retriever(
    repository,
    integration_video_id,
    integration_user_id,
    sample_documents,
):
    """Test real embeddings, Qdrant retrieval and VideoRetriever."""

    youtube_video_id = f"test_{uuid.uuid4().hex[:7]}"

    retriever = VideoRetriever(vector_repository=repository)

    try:
        # Store real embeddings in Qdrant.
        inserted_count = repository.upsert_chunks(
            documents=sample_documents,
            video_id=integration_video_id,
            youtube_video_id=youtube_video_id,
            user_id=integration_user_id,
        )

        assert inserted_count == len(sample_documents)

        # Retrieve only this user's relevant chunks.
        results = retriever.retrieve(
            query="How do computers learn from data?",
            video_id=integration_video_id,
            user_id=integration_user_id,
            top_k=3,
        )

        assert len(results) > 0

        assert all(
            isinstance(document, Document)
            for document in results
        )

        assert all(
            document.metadata["video_id"] == integration_video_id
            for document in results
        )

        assert all(
            document.metadata["user_id"] == integration_user_id
            for document in results
        )

        assert all(
            isinstance(document.metadata["score"], float)
            for document in results
        )

    finally:
        # Clean up only this user's test vectors.
        repository.delete_chunks_by_video_id(
            integration_video_id,
            integration_user_id,
        )


def test_retriever_does_not_return_another_users_vectors(
    repository,
    integration_video_id,
    integration_user_id,
    another_integration_user_id,
    sample_documents,
):
    """Verify that one user cannot retrieve another user's vectors."""

    youtube_video_id = f"test_{uuid.uuid4().hex[:7]}"

    retriever = VideoRetriever(vector_repository=repository)

    try:
        inserted_count = repository.upsert_chunks(
            documents=sample_documents,
            video_id=integration_video_id,
            youtube_video_id=youtube_video_id,
            user_id=integration_user_id,
        )

        assert inserted_count == len(sample_documents)

        # Owner should retrieve their own vectors.
        owner_results = retriever.retrieve(
            query="How do computers learn from data?",
            video_id=integration_video_id,
            user_id=integration_user_id,
            top_k=3,
        )

        assert len(owner_results) > 0

        # Another user must not retrieve those vectors.
        other_user_results = retriever.retrieve(
            query="How do computers learn from data?",
            video_id=integration_video_id,
            user_id=another_integration_user_id,
            top_k=3,
        )

        assert other_user_results == []

    finally:
        repository.delete_chunks_by_video_id(
            integration_video_id,
            integration_user_id,
        )

        repository.delete_chunks_by_video_id(
            integration_video_id,
            another_integration_user_id,
        )




def test_retriever_does_not_return_another_videos_vectors_for_same_user(
    repository,
    integration_video_id,
    integration_user_id,
    sample_documents,
):
    """Verify that a user cannot retrieve chunks belonging to another video."""

    another_video_id = integration_video_id + 1
    youtube_video_id = f"test_{uuid.uuid4().hex[:7]}"

    retriever = VideoRetriever(vector_repository=repository)

    try:
        inserted_count = repository.upsert_chunks(
            documents=sample_documents,
            video_id=integration_video_id,
            youtube_video_id=youtube_video_id,
            user_id=integration_user_id,
        )

        assert inserted_count == len(sample_documents)

        # The same user should retrieve their own video's vectors.
        owner_results = retriever.retrieve(
            query="How do computers learn from data?",
            video_id=integration_video_id,
            user_id=integration_user_id,
            top_k=3,
        )

        assert len(owner_results) > 0

        # The same user must not retrieve vectors using another video ID.
        another_video_results = retriever.retrieve(
            query="How do computers learn from data?",
            video_id=another_video_id,
            user_id=integration_user_id,
            top_k=3,
        )

        assert another_video_results == []

    finally:
        repository.delete_chunks_by_video_id(
            integration_video_id,
            integration_user_id,
        )
        repository.delete_chunks_by_video_id(
            another_video_id,
            integration_user_id,
        )
