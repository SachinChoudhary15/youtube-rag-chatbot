
from unittest.mock import MagicMock, patch
from uuid import NAMESPACE_URL, uuid5

import pytest
from langchain_core.documents import Document
from qdrant_client.http import models

from app.vectorstore.repository import VectorRepository


TEST_USER_ID = 7
TEST_VIDEO_ID = 1
TEST_YOUTUBE_VIDEO_ID = "test_video_123"


@pytest.fixture
def mock_repository():
    with (
        patch("app.vectorstore.repository.get_qdrant_client") as mock_client,
        patch("app.vectorstore.repository.HuggingFaceEmbedding") as mock_embedding,
    ):
        repository = VectorRepository()

        repository.client = mock_client.return_value
        repository.embedding_model = mock_embedding.return_value
        repository.client.scroll.return_value = ([], None)

        return repository


@pytest.fixture
def sample_documents():
    return [
        Document(
            page_content="Introduction to Python",
            metadata={
                "chunk_index": 0,
                "start_time": 0.0,
                "end_time": 5.0,
            },
        ),
        Document(
            page_content="Machine Learning basics",
            metadata={
                "chunk_index": 1,
                "start_time": 5.0,
                "end_time": 10.0,
            },
        ),
    ]


def valid_embeddings(count):
    return [[0.1] * 1024 for _ in range(count)]


def assert_user_video_filter(query_filter, video_id, user_id):
    assert isinstance(query_filter, models.Filter)

    conditions = query_filter.must

    assert any(
        condition.key == "video_id"
        and condition.match.value == video_id
        for condition in conditions
    )

    assert any(
        condition.key == "user_id"
        and condition.match.value == user_id
        for condition in conditions
    )


def test_upsert_chunks_success(mock_repository, sample_documents):
    mock_repository.embedding_model.embed_documents.return_value = (
        valid_embeddings(2)
    )

    result = mock_repository.upsert_chunks(
        sample_documents,
        video_id=TEST_VIDEO_ID,
        youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    assert result == 2

    mock_repository.embedding_model.embed_documents.assert_called_once_with(
        [
            "Introduction to Python",
            "Machine Learning basics",
        ]
    )

    mock_repository.client.upsert.assert_called_once()

    call_kwargs = mock_repository.client.upsert.call_args.kwargs

    assert call_kwargs["collection_name"] == mock_repository.collection_name
    assert len(call_kwargs["points"]) == 2
    assert call_kwargs["wait"] is True


def test_upsert_chunks_empty_documents(mock_repository):
    result = mock_repository.upsert_chunks(
        [],
        video_id=TEST_VIDEO_ID,
        youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    assert result == 0

    mock_repository.embedding_model.embed_documents.assert_not_called()
    mock_repository.client.scroll.assert_not_called()
    mock_repository.client.upsert.assert_not_called()


@pytest.mark.parametrize("video_id", [0, -1, "1", True, None])
def test_upsert_chunks_invalid_video_id(
    mock_repository,
    sample_documents,
    video_id,
):
    with pytest.raises(ValueError):
        mock_repository.upsert_chunks(
            sample_documents,
            video_id=video_id,
            youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
            user_id=TEST_USER_ID,
        )


@pytest.mark.parametrize("user_id", [0, -1, "7", True, None])
def test_upsert_chunks_invalid_user_id(
    mock_repository,
    sample_documents,
    user_id,
):
    with pytest.raises(ValueError):
        mock_repository.upsert_chunks(
            sample_documents,
            video_id=TEST_VIDEO_ID,
            youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
            user_id=user_id,
        )


@pytest.mark.parametrize(
    "youtube_video_id",
    ["", " ", None, 123],
)
def test_upsert_chunks_invalid_youtube_video_id(
    mock_repository,
    sample_documents,
    youtube_video_id,
):
    with pytest.raises(ValueError):
        mock_repository.upsert_chunks(
            sample_documents,
            video_id=TEST_VIDEO_ID,
            youtube_video_id=youtube_video_id,
            user_id=TEST_USER_ID,
        )


def test_upsert_chunks_skips_empty_documents(mock_repository):
    documents = [
        Document(page_content="   ", metadata={}),
        Document(
            page_content="Valid transcript",
            metadata={"chunk_index": 0},
        ),
    ]

    mock_repository.embedding_model.embed_documents.return_value = (
        valid_embeddings(1)
    )

    result = mock_repository.upsert_chunks(
        documents,
        video_id=TEST_VIDEO_ID,
        youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    assert result == 1

    points = mock_repository.client.upsert.call_args.kwargs["points"]

    assert len(points) == 1
    assert points[0].payload["text"] == "Valid transcript"
    assert points[0].payload["user_id"] == TEST_USER_ID


def test_upsert_chunks_embedding_count_mismatch(
    mock_repository,
    sample_documents,
):
    mock_repository.embedding_model.embed_documents.return_value = (
        valid_embeddings(1)
    )

    with pytest.raises(ValueError, match="Embedding count"):
        mock_repository.upsert_chunks(
            sample_documents,
            video_id=TEST_VIDEO_ID,
            youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
            user_id=TEST_USER_ID,
        )

    mock_repository.client.upsert.assert_not_called()


def test_upsert_chunks_invalid_embedding_dimension(
    mock_repository,
    sample_documents,
):
    mock_repository.embedding_model.embed_documents.return_value = [
        [0.1] * 100,
        [0.2] * 1024,
    ]

    with pytest.raises(ValueError, match="Embedding dimension"):
        mock_repository.upsert_chunks(
            sample_documents,
            video_id=TEST_VIDEO_ID,
            youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
            user_id=TEST_USER_ID,
        )

    mock_repository.client.upsert.assert_not_called()


def test_upsert_chunks_payload(mock_repository, sample_documents):
    mock_repository.embedding_model.embed_documents.return_value = (
        valid_embeddings(2)
    )

    mock_repository.upsert_chunks(
        sample_documents,
        video_id=10,
        youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    points = mock_repository.client.upsert.call_args.kwargs["points"]

    assert points[0].payload == {
        "chunk_index": 0,
        "start_time": 0.0,
        "end_time": 5.0,
        "video_id": 10,
        "user_id": TEST_USER_ID,
        "youtube_video_id": TEST_YOUTUBE_VIDEO_ID,
        "text": "Introduction to Python",
    }


def test_upsert_chunks_uses_user_specific_deterministic_uuid_ids(
    mock_repository,
    sample_documents,
):
    mock_repository.embedding_model.embed_documents.return_value = (
        valid_embeddings(2)
    )

    mock_repository.upsert_chunks(
        sample_documents,
        video_id=TEST_VIDEO_ID,
        youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    first_points = mock_repository.client.upsert.call_args.kwargs["points"]
    first_ids = [point.id for point in first_points]

    expected_ids = [
        str(uuid5(
            NAMESPACE_URL,
            f"{TEST_USER_ID}:{TEST_YOUTUBE_VIDEO_ID}:0",
        )),
        str(uuid5(
            NAMESPACE_URL,
            f"{TEST_USER_ID}:{TEST_YOUTUBE_VIDEO_ID}:1",
        )),
    ]

    assert first_ids == expected_ids

    mock_repository.client.upsert.reset_mock()

    mock_repository.upsert_chunks(
        sample_documents,
        video_id=TEST_VIDEO_ID,
        youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    second_points = mock_repository.client.upsert.call_args.kwargs["points"]
    second_ids = [point.id for point in second_points]

    assert second_ids == first_ids


def test_upsert_chunks_generates_different_ids_for_different_users(
    mock_repository,
    sample_documents,
):
    mock_repository.embedding_model.embed_documents.return_value = (
        valid_embeddings(2)
    )

    mock_repository.upsert_chunks(
        sample_documents,
        video_id=TEST_VIDEO_ID,
        youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
        user_id=7,
    )

    first_ids = [
        point.id
        for point in mock_repository.client.upsert.call_args.kwargs["points"]
    ]

    mock_repository.client.upsert.reset_mock()

    mock_repository.upsert_chunks(
        sample_documents,
        video_id=TEST_VIDEO_ID,
        youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
        user_id=8,
    )

    second_ids = [
        point.id
        for point in mock_repository.client.upsert.call_args.kwargs["points"]
    ]

    assert first_ids != second_ids


def test_upsert_chunks_deletes_stale_points(
    mock_repository,
    sample_documents,
):
    old_id = "old-stale-point-id"

    mock_repository.client.scroll.side_effect = [
        ([MagicMock(id=old_id)], None),
    ]

    mock_repository.embedding_model.embed_documents.return_value = (
        valid_embeddings(2)
    )

    result = mock_repository.upsert_chunks(
        sample_documents,
        video_id=TEST_VIDEO_ID,
        youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    assert result == 2

    mock_repository.client.upsert.assert_called_once()
    mock_repository.client.delete.assert_called_once()

    delete_kwargs = mock_repository.client.delete.call_args.kwargs

    assert delete_kwargs["points_selector"].points == [old_id]
    assert delete_kwargs["wait"] is True


def test_upsert_chunks_does_not_delete_when_no_stale_points(
    mock_repository,
    sample_documents,
):
    mock_repository.embedding_model.embed_documents.return_value = (
        valid_embeddings(2)
    )

    mock_repository.upsert_chunks(
        sample_documents,
        video_id=TEST_VIDEO_ID,
        youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    mock_repository.client.delete.assert_not_called()


def test_upsert_chunks_does_not_delete_if_upsert_fails(
    mock_repository,
    sample_documents,
):
    mock_repository.client.scroll.return_value = (
        [MagicMock(id="old-point")],
        None,
    )

    mock_repository.embedding_model.embed_documents.return_value = (
        valid_embeddings(2)
    )

    mock_repository.client.upsert.side_effect = RuntimeError(
        "Qdrant upsert failed"
    )

    with pytest.raises(RuntimeError, match="Qdrant upsert failed"):
        mock_repository.upsert_chunks(
            sample_documents,
            video_id=TEST_VIDEO_ID,
            youtube_video_id=TEST_YOUTUBE_VIDEO_ID,
            user_id=TEST_USER_ID,
        )

    mock_repository.client.delete.assert_not_called()


def test_search_similar_chunks_success(mock_repository):
    mock_point = MagicMock()
    mock_point.id = "point-1"
    mock_point.score = 0.95
    mock_point.payload = {
        "text": "Python is a programming language",
        "video_id": TEST_VIDEO_ID,
        "user_id": TEST_USER_ID,
        "chunk_index": 0,
    }

    mock_repository.client.query_points.return_value.points = [mock_point]
    mock_repository.embedding_model.embed_query.return_value = [0.1] * 1024

    result = mock_repository.search_similar_chunks(
        query="What is Python?",
        video_id=TEST_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    assert len(result) == 1
    assert result[0].page_content == "Python is a programming language"


def test_search_similar_chunks_empty_query(mock_repository):
    with pytest.raises(ValueError):
        mock_repository.search_similar_chunks(
            query=" ",
            video_id=TEST_VIDEO_ID,
            user_id=TEST_USER_ID,
        )


def test_search_similar_chunks_invalid_video_id(mock_repository):
    with pytest.raises(ValueError):
        mock_repository.search_similar_chunks(
            query="Python",
            video_id=0,
            user_id=TEST_USER_ID,
        )


@pytest.mark.parametrize("user_id", [0, -1, "7", True, None])
def test_search_similar_chunks_invalid_user_id(mock_repository, user_id):
    with pytest.raises(ValueError):
        mock_repository.search_similar_chunks(
            query="Python",
            video_id=TEST_VIDEO_ID,
            user_id=user_id,
        )


@pytest.mark.parametrize("top_k", [0, -1, "5", True])
def test_search_similar_chunks_invalid_top_k(mock_repository, top_k):
    with pytest.raises(ValueError):
        mock_repository.search_similar_chunks(
            query="Python",
            video_id=TEST_VIDEO_ID,
            user_id=TEST_USER_ID,
            top_k=top_k,
        )


def test_search_similar_chunks_no_results(mock_repository):
    mock_repository.client.query_points.return_value.points = []
    mock_repository.embedding_model.embed_query.return_value = [0.1] * 1024

    result = mock_repository.search_similar_chunks(
        query="Python",
        video_id=TEST_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    assert result == []


def test_search_similar_chunks_video_and_user_filter(mock_repository):
    mock_repository.client.query_points.return_value.points = []
    mock_repository.embedding_model.embed_query.return_value = [0.1] * 1024

    mock_repository.search_similar_chunks(
        query="Python",
        video_id=5,
        user_id=TEST_USER_ID,
    )

    call_kwargs = mock_repository.client.query_points.call_args.kwargs

    assert_user_video_filter(
        call_kwargs["query_filter"],
        video_id=5,
        user_id=TEST_USER_ID,
    )


def test_delete_chunks_by_video_id_success(mock_repository):
    mock_repository.delete_chunks_by_video_id(
        video_id=TEST_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    mock_repository.client.delete.assert_called_once()

    call_kwargs = mock_repository.client.delete.call_args.kwargs

    assert_user_video_filter(
        call_kwargs["points_selector"].filter,
        video_id=TEST_VIDEO_ID,
        user_id=TEST_USER_ID,
    )


@pytest.mark.parametrize("video_id", [0, -1, "1", True, None])
def test_delete_chunks_by_video_id_invalid_video_id(
    mock_repository,
    video_id,
):
    with pytest.raises(ValueError):
        mock_repository.delete_chunks_by_video_id(
            video_id=video_id,
            user_id=TEST_USER_ID,
        )


@pytest.mark.parametrize("user_id", [0, -1, "7", True, None])
def test_delete_chunks_by_video_id_invalid_user_id(mock_repository, user_id):
    with pytest.raises(ValueError):
        mock_repository.delete_chunks_by_video_id(
            video_id=TEST_VIDEO_ID,
            user_id=user_id,
        )


def test_get_chunks_by_video_id_success(mock_repository):
    mock_point = MagicMock()
    mock_point.id = "point-1"
    mock_point.payload = {
        "text": "Python introduction",
        "video_id": TEST_VIDEO_ID,
        "user_id": TEST_USER_ID,
        "chunk_index": 0,
    }

    mock_repository.client.scroll.return_value = ([mock_point], None)

    result = mock_repository.get_chunks_by_video_id(
        video_id=TEST_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    assert len(result) == 1
    assert isinstance(result[0], Document)
    assert result[0].page_content == "Python introduction"
    assert result[0].metadata["video_id"] == TEST_VIDEO_ID
    assert result[0].metadata["chunk_index"] == 0


def test_get_chunks_by_video_id_uses_user_and_video_filter(mock_repository):
    mock_repository.client.scroll.return_value = ([], None)

    mock_repository.get_chunks_by_video_id(
        video_id=TEST_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    call_kwargs = mock_repository.client.scroll.call_args.kwargs

    assert_user_video_filter(
        call_kwargs["scroll_filter"],
        video_id=TEST_VIDEO_ID,
        user_id=TEST_USER_ID,
    )


def test_get_chunks_by_video_id_empty_results(mock_repository):
    mock_repository.client.scroll.return_value = ([], None)

    result = mock_repository.get_chunks_by_video_id(
        video_id=TEST_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    assert result == []


@pytest.mark.parametrize("video_id", [0, -1, "1", True, None])
def test_get_chunks_by_video_id_invalid_video_id(mock_repository, video_id):
    with pytest.raises(ValueError):
        mock_repository.get_chunks_by_video_id(
            video_id=video_id,
            user_id=TEST_USER_ID,
        )


@pytest.mark.parametrize("user_id", [0, -1, "7", True, None])
def test_get_chunks_by_video_id_invalid_user_id(mock_repository, user_id):
    with pytest.raises(ValueError):
        mock_repository.get_chunks_by_video_id(
            video_id=TEST_VIDEO_ID,
            user_id=user_id,
        )


def test_get_chunks_by_video_id_pagination(mock_repository):
    first_point = MagicMock()
    first_point.id = "point-1"
    first_point.payload = {
        "text": "First chunk",
        "video_id": TEST_VIDEO_ID,
        "user_id": TEST_USER_ID,
        "chunk_index": 0,
    }

    second_point = MagicMock()
    second_point.id = "point-2"
    second_point.payload = {
        "text": "Second chunk",
        "video_id": TEST_VIDEO_ID,
        "user_id": TEST_USER_ID,
        "chunk_index": 1,
    }

    mock_repository.client.scroll.side_effect = [
        ([first_point], "next-page"),
        ([second_point], None),
    ]

    result = mock_repository.get_chunks_by_video_id(
        video_id=TEST_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    assert len(result) == 2
    assert result[0].page_content == "First chunk"
    assert result[1].page_content == "Second chunk"
    assert mock_repository.client.scroll.call_count == 2


def test_count_chunks_by_video_id_success(mock_repository):
    mock_repository.client.count.return_value.count = 5

    result = mock_repository.count_chunks_by_video_id(
        video_id=TEST_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    assert result == 5

    call_kwargs = mock_repository.client.count.call_args.kwargs

    assert_user_video_filter(
        call_kwargs["count_filter"],
        video_id=TEST_VIDEO_ID,
        user_id=TEST_USER_ID,
    )


def test_count_chunks_by_video_id_zero_chunks(mock_repository):
    mock_repository.client.count.return_value.count = 0

    result = mock_repository.count_chunks_by_video_id(
        video_id=TEST_VIDEO_ID,
        user_id=TEST_USER_ID,
    )

    assert result == 0


@pytest.mark.parametrize("video_id", [0, -1, "1", True, None])
def test_count_chunks_by_video_id_invalid_video_id(mock_repository, video_id):
    with pytest.raises(ValueError):
        mock_repository.count_chunks_by_video_id(
            video_id=video_id,
            user_id=TEST_USER_ID,
        )


@pytest.mark.parametrize("user_id", [0, -1, "7", True, None])
def test_count_chunks_by_video_id_invalid_user_id(mock_repository, user_id):
    with pytest.raises(ValueError):
        mock_repository.count_chunks_by_video_id(
            video_id=TEST_VIDEO_ID,
            user_id=user_id,
        )
