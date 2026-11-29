
from unittest.mock import patch

import pytest
from qdrant_client.http import models

from app.vectorstore.qdrant_client import (
    get_qdrant_client,
    check_qdrant_connection,
    create_collection,
)


def test_get_qdrant_client():
    get_qdrant_client.cache_clear()

    with patch(
        "app.vectorstore.qdrant_client.QdrantClient"
    ) as mock_client:
        client = get_qdrant_client()

        mock_client.assert_called_once_with(
            url="http://localhost:6333",
            api_key=None,
            timeout=30,
        )

        assert client is mock_client.return_value

    get_qdrant_client.cache_clear()


def test_check_qdrant_connection():
    with patch(
        "app.vectorstore.qdrant_client.get_qdrant_client"
    ) as mock_get_client:
        mock_client = mock_get_client.return_value
        mock_client.get_collections.return_value = []

        result = check_qdrant_connection()

        assert result is True
        mock_client.get_collections.assert_called_once()


def test_create_collection():
    with patch(
        "app.vectorstore.qdrant_client.get_qdrant_client"
    ) as mock_get_client:
        mock_client = mock_get_client.return_value
        mock_client.collection_exists.return_value = False
        mock_client.get_collection.return_value.payload_schema = {}

        create_collection()

        mock_client.collection_exists.assert_called_once_with(
            "youtube_transcripts"
        )

        mock_client.create_collection.assert_called_once()

        mock_client.create_payload_index.assert_called_once_with(
            collection_name="youtube_transcripts",
            field_name="video_id",
            field_schema=models.PayloadSchemaType.INTEGER,
            wait=True,
        )


def test_create_collection_already_exists():
    with patch(
        "app.vectorstore.qdrant_client.get_qdrant_client"
    ) as mock_get_client:
        mock_client = mock_get_client.return_value
        mock_client.collection_exists.return_value = True
        mock_client.get_collection.return_value.payload_schema = {
            "video_id": object()
        }

        create_collection()

        mock_client.collection_exists.assert_called_once_with(
            "youtube_transcripts"
        )

        mock_client.create_collection.assert_not_called()
        mock_client.create_payload_index.assert_not_called()


def test_create_payload_index_when_collection_exists():
    with patch(
        "app.vectorstore.qdrant_client.get_qdrant_client"
    ) as mock_get_client:
        mock_client = mock_get_client.return_value
        mock_client.collection_exists.return_value = True
        mock_client.get_collection.return_value.payload_schema = {}

        create_collection()

        mock_client.create_collection.assert_not_called()

        mock_client.create_payload_index.assert_called_once_with(
            collection_name="youtube_transcripts",
            field_name="video_id",
            field_schema=models.PayloadSchemaType.INTEGER,
            wait=True,
        )


def test_create_collection_with_invalid_distance():
    with (
        patch(
            "app.vectorstore.qdrant_client.get_qdrant_client"
        ) as mock_get_client,
        patch(
            "app.vectorstore.qdrant_client.settings.QDRANT_DISTANCE",
            "INVALID",
        ),
    ):
        mock_client = mock_get_client.return_value
        mock_client.collection_exists.return_value = False

        with pytest.raises(ValueError, match="Unsupported Qdrant distance"):
            create_collection()

        mock_client.create_collection.assert_not_called()
