


from unittest.mock import MagicMock, patch

from app.embeddings.huggingface_embeddings import (
    HuggingFaceEmbedding,
    get_embedding_client,
)


def test_embedding_client_initialization():
    get_embedding_client.cache_clear()

    with patch(
        "app.embeddings.huggingface_embeddings.HuggingFaceEmbeddings"
    ) as mock_embeddings:

        client = get_embedding_client()

        mock_embeddings.assert_called_once()

        assert client is mock_embeddings.return_value

    get_embedding_client.cache_clear()


def test_embed_documents():
    get_embedding_client.cache_clear()

    mock_client = MagicMock()
    mock_client.embed_documents.return_value = [
        [0.1] * 1024,
        [0.2] * 1024,
    ]

    with patch(
        "app.embeddings.huggingface_embeddings.get_embedding_client",
        return_value=mock_client,
    ):
        embedding = HuggingFaceEmbedding()

        texts = [
            "Python is a programming language.",
            "Machine learning uses data.",
        ]

        result = embedding.embed_documents(texts)

        assert len(result) == 2
        assert len(result[0]) == 1024
        assert len(result[1]) == 1024

        mock_client.embed_documents.assert_called_once_with(texts)


def test_embed_query():
    get_embedding_client.cache_clear()

    mock_client = MagicMock()
    mock_client.embed_query.return_value = [0.5] * 1024

    with patch(
        "app.embeddings.huggingface_embeddings.get_embedding_client",
        return_value=mock_client,
    ):
        embedding = HuggingFaceEmbedding()

        query = "What is Python?"

        result = embedding.embed_query(query)

        assert len(result) == 1024
        mock_client.embed_query.assert_called_once_with(query)


def test_embedding_dimension():
    embedding = HuggingFaceEmbedding.__new__(HuggingFaceEmbedding)

    assert embedding.embedding_dimension == 1024
