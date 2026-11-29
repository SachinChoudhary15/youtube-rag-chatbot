
import uuid

import pytest

from app.ingestion.pipeline import VideoIngestionPipeline
from app.vectorstore.qdrant_client import create_collection


@pytest.fixture
def integration_video_id():
    """Generate a unique internal video ID for integration testing."""
    return 900000 + uuid.uuid4().int % 900000


@pytest.fixture
def integration_user_id():
    """Generate a unique owner ID for integration testing."""
    return 700000 + uuid.uuid4().int % 200000


@pytest.fixture
def sample_transcript():
    """Provide realistic transcript segments."""
    return [
        {
            "text": (
                "Machine learning is a branch of artificial intelligence "
                "that enables computers to learn patterns from data."
            ),
            "start": 0.0,
            "duration": 8.0,
            "end": 8.0,
        },
        {
            "text": (
                "Supervised learning uses labeled datasets to train "
                "models for classification and regression tasks."
            ),
            "start": 8.0,
            "duration": 8.0,
            "end": 16.0,
        },
        {
            "text": (
                "Deep learning uses neural networks with multiple layers "
                "to learn complex representations from large datasets."
            ),
            "start": 16.0,
            "duration": 8.0,
            "end": 24.0,
        },
    ]


def test_real_ingestion_pipeline(
    monkeypatch,
    integration_video_id,
    integration_user_id,
    sample_transcript,
):
    """Test real preprocessing, chunking, embeddings and Qdrant storage."""

    youtube_video_id = "aB3dE5fG7hI"

    # Ensure Qdrant collection and payload index exist.
    create_collection()

    # Mock only the external YouTube transcript request.
    monkeypatch.setattr(
        "app.ingestion.pipeline.fetch_transcript",
        lambda video_id: sample_transcript,
    )

    pipeline = VideoIngestionPipeline()

    try:
        # Run the actual ingestion pipeline.
        result = pipeline.ingest_video(
            video_id=integration_video_id,
            youtube_video_id=youtube_video_id,
            user_id=integration_user_id,
        )

        # Verify ingestion response.
        assert result["video_id"] == integration_video_id
        assert result["youtube_video_id"] == youtube_video_id
        assert result["user_id"] == integration_user_id
        assert result["total_chunks"] > 0
        assert result["status"] == "completed"

        # Verify actual chunks stored in Qdrant.
        stored_count = (
            pipeline.vector_repository.count_chunks_by_video_id(
                video_id=integration_video_id,
                user_id=integration_user_id,
            )
        )

        assert stored_count == result["total_chunks"]

        # Verify similarity search against real stored vectors.
        search_results = (
            pipeline.vector_repository.search_similar_chunks(
                query="What is machine learning?",
                video_id=integration_video_id,
                user_id=integration_user_id,
                top_k=3,
            )
        )

        assert len(search_results) > 0

        assert all(
            document.metadata["video_id"] == integration_video_id
            for document in search_results
        )

        assert all(
            document.metadata["user_id"] == integration_user_id
            for document in search_results
        )

    finally:
        # Always clean up only this user's test data.
        pipeline.vector_repository.delete_chunks_by_video_id(
            video_id=integration_video_id,
            user_id=integration_user_id,
        )
