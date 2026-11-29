
import uuid

import pytest
from langchain_core.documents import Document
from qdrant_client.http import models

from app.core.config import settings
from app.embeddings.huggingface_embeddings import HuggingFaceEmbedding
from app.vectorstore.qdrant_client import get_qdrant_client
from app.vectorstore.repository import VectorRepository


@pytest.fixture(scope="module")
def integration_video_id():
    """Generate a unique video ID for integration testing."""
    return 900000 + uuid.uuid4().int % 900000


@pytest.fixture(scope="module")
def integration_user_id():
    """Generate a unique user ID for integration testing."""
    return 700000 + uuid.uuid4().int % 200000


@pytest.fixture(scope="module")
def vector_repository():
    """Create a repository connected to the real Qdrant instance."""
    client = get_qdrant_client()
    collection_name = settings.QDRANT_COLLECTION_NAME

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=settings.QDRANT_VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )

    repository = VectorRepository()

    yield repository


@pytest.fixture(scope="module")
def sample_documents():
    """Provide sample transcript chunks."""
    return [
        Document(
            page_content=(
                "Machine learning is a branch of artificial intelligence "
                "that enables computers to learn from data."
            ),
            metadata={
                "chunk_index": 0,
                "start_time": 0.0,
                "end_time": 12.5,
            },
        ),
        Document(
            page_content=(
                "Deep learning uses neural networks with multiple layers "
                "to learn complex patterns."
            ),
            metadata={
                "chunk_index": 1,
                "start_time": 12.5,
                "end_time": 25.0,
            },
        ),
    ]


def test_real_embedding_dimension():
    """Verify that BGE-M3 produces vectors of the configured dimension."""
    embedding_model = HuggingFaceEmbedding()

    vector = embedding_model.embed_query(
        "What is machine learning?"
    )

    assert len(vector) == settings.QDRANT_VECTOR_SIZE
    assert all(isinstance(value, float) for value in vector)


def test_upsert_and_search_real_qdrant(
    vector_repository,
    sample_documents,
    integration_video_id,
    integration_user_id,
):
    """Verify real embedding generation, Qdrant upsert and search."""
    youtube_video_id = f"test_{uuid.uuid4().hex[:7]}"

    inserted_count = vector_repository.upsert_chunks(
        documents=sample_documents,
        video_id=integration_video_id,
        youtube_video_id=youtube_video_id,
        user_id=integration_user_id,
    )

    assert inserted_count == len(sample_documents)

    results = vector_repository.search_similar_chunks(
        query="What is machine learning?",
        video_id=integration_video_id,
        user_id=integration_user_id,
        top_k=2,
    )

    assert len(results) > 0

    assert all(
        result.metadata["video_id"] == integration_video_id
        for result in results
    )

    assert all(
        result.metadata["user_id"] == integration_user_id
        for result in results
    )

    vector_repository.delete_chunks_by_video_id(
        video_id=integration_video_id,
        user_id=integration_user_id,
    )

    remaining_chunks = vector_repository.get_chunks_by_video_id(
        video_id=integration_video_id,
        user_id=integration_user_id,
    )

    assert remaining_chunks == []


def test_real_qdrant_chunk_count(
    vector_repository,
    sample_documents,
    integration_video_id,
    integration_user_id,
):
    """Verify that Qdrant stores and counts chunks correctly."""
    youtube_video_id = f"count_{uuid.uuid4().hex[:7]}"

    inserted_count = vector_repository.upsert_chunks(
        documents=sample_documents,
        video_id=integration_video_id,
        youtube_video_id=youtube_video_id,
        user_id=integration_user_id,
    )

    assert inserted_count == 2

    count = vector_repository.count_chunks_by_video_id(
        video_id=integration_video_id,
        user_id=integration_user_id,
    )

    assert count == 2

    vector_repository.delete_chunks_by_video_id(
        video_id=integration_video_id,
        user_id=integration_user_id,
    )

    assert vector_repository.count_chunks_by_video_id(
        video_id=integration_video_id,
        user_id=integration_user_id,
    ) == 0
