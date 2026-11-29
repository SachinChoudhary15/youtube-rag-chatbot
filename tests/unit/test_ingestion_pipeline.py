
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from app.ingestion.pipeline import VideoIngestionPipeline


@pytest.fixture
def mock_repository():
    return MagicMock()


@pytest.fixture
def pipeline(mock_repository):
    return VideoIngestionPipeline(vector_repository=mock_repository)


@pytest.fixture
def sample_transcript():
    return [
        {
            "text": "Machine learning is a subset of artificial intelligence.",
            "start": 0.0,
            "duration": 4.5,
            "end": 4.5,
        },
        {
            "text": "It helps computers learn from data.",
            "start": 4.5,
            "duration": 3.2,
            "end": 7.7,
        },
    ]


@pytest.fixture
def sample_documents():
    return [
        Document(
            page_content="Machine learning is a subset of artificial intelligence.",
            metadata={
                "chunk_index": 0,
                "start_time": 0.0,
                "end_time": 4.5,
            },
        ),
        Document(
            page_content="It helps computers learn from data.",
            metadata={
                "chunk_index": 1,
                "start_time": 4.5,
                "end_time": 7.7,
            },
        ),
    ]


@patch("app.ingestion.pipeline.split_transcript_into_chunks")
@patch("app.ingestion.pipeline.preprocess_transcript")
@patch("app.ingestion.pipeline.fetch_transcript")
def test_ingest_video_success(
    mock_fetch,
    mock_preprocess,
    mock_chunking,
    pipeline,
    mock_repository,
    sample_transcript,
    sample_documents,
):
    mock_fetch.return_value = sample_transcript
    mock_preprocess.return_value = sample_transcript
    mock_chunking.return_value = sample_documents
    mock_repository.upsert_chunks.return_value = 2

    result = pipeline.ingest_video(
        video_id=15,
        youtube_video_id="Gfr50f6ZBvo",
        user_id=7,
    )

    assert result == {
        "video_id": 15,
        "youtube_video_id": "Gfr50f6ZBvo",
        "user_id": 7,
        "total_chunks": 2,
        "status": "completed",
    }

    mock_fetch.assert_called_once_with("Gfr50f6ZBvo")
    mock_preprocess.assert_called_once_with(sample_transcript)
    mock_chunking.assert_called_once_with(sample_transcript)

    mock_repository.upsert_chunks.assert_called_once_with(
        documents=sample_documents,
        video_id=15,
        youtube_video_id="Gfr50f6ZBvo",
        user_id=7,
    )


@pytest.mark.parametrize("video_id", [0, -1, "15", True, None])
def test_ingest_video_invalid_database_video_id(pipeline, video_id):
    with pytest.raises(
        ValueError,
        match="video_id must be a positive integer",
    ):
        pipeline.ingest_video(
            video_id=video_id,
            youtube_video_id="Gfr50f6ZBvo",
            user_id=7,
        )


@pytest.mark.parametrize("user_id", [0, -1, "7", True, None])
def test_ingest_video_invalid_user_id(pipeline, user_id):
    with pytest.raises(
        ValueError,
        match="user_id must be a positive integer",
    ):
        pipeline.ingest_video(
            video_id=15,
            youtube_video_id="Gfr50f6ZBvo",
            user_id=user_id,
        )


@pytest.mark.parametrize(
    "youtube_video_id",
    ["", "   ", None, 123, "invalid_id"],
)
def test_ingest_video_invalid_youtube_video_id(
    pipeline,
    youtube_video_id,
):
    with pytest.raises(ValueError):
        pipeline.ingest_video(
            video_id=15,
            youtube_video_id=youtube_video_id,
            user_id=7,
        )


@patch("app.ingestion.pipeline.fetch_transcript")
def test_ingest_video_empty_transcript(mock_fetch, pipeline):
    mock_fetch.return_value = []

    with pytest.raises(
        ValueError,
        match="No transcript available",
    ):
        pipeline.ingest_video(
            video_id=15,
            youtube_video_id="Gfr50f6ZBvo",
            user_id=7,
        )


@patch("app.ingestion.pipeline.preprocess_transcript")
@patch("app.ingestion.pipeline.fetch_transcript")
def test_ingest_video_empty_cleaned_transcript(
    mock_fetch,
    mock_preprocess,
    pipeline,
    sample_transcript,
):
    mock_fetch.return_value = sample_transcript
    mock_preprocess.return_value = []

    with pytest.raises(
        ValueError,
        match="Transcript contains no valid text",
    ):
        pipeline.ingest_video(
            video_id=15,
            youtube_video_id="Gfr50f6ZBvo",
            user_id=7,
        )


@patch("app.ingestion.pipeline.split_transcript_into_chunks")
@patch("app.ingestion.pipeline.preprocess_transcript")
@patch("app.ingestion.pipeline.fetch_transcript")
def test_ingest_video_no_chunks_generated(
    mock_fetch,
    mock_preprocess,
    mock_chunking,
    pipeline,
    sample_transcript,
):
    mock_fetch.return_value = sample_transcript
    mock_preprocess.return_value = sample_transcript
    mock_chunking.return_value = []

    with pytest.raises(
        ValueError,
        match="No chunks generated",
    ):
        pipeline.ingest_video(
            video_id=15,
            youtube_video_id="Gfr50f6ZBvo",
            user_id=7,
        )


@patch("app.ingestion.pipeline.split_transcript_into_chunks")
@patch("app.ingestion.pipeline.preprocess_transcript")
@patch("app.ingestion.pipeline.fetch_transcript")
def test_ingest_video_repository_returns_zero(
    mock_fetch,
    mock_preprocess,
    mock_chunking,
    pipeline,
    mock_repository,
    sample_transcript,
    sample_documents,
):
    mock_fetch.return_value = sample_transcript
    mock_preprocess.return_value = sample_transcript
    mock_chunking.return_value = sample_documents
    mock_repository.upsert_chunks.return_value = 0

    with pytest.raises(
        ValueError,
        match="No transcript chunks were stored",
    ):
        pipeline.ingest_video(
            video_id=15,
            youtube_video_id="Gfr50f6ZBvo",
            user_id=7,
        )
