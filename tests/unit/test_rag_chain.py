
import pytest
from unittest.mock import MagicMock

from langchain_core.documents import Document

from app.rag.chain import RAGChain


@pytest.fixture
def mock_retriever():
    return MagicMock()


@pytest.fixture
def mock_generator():
    return MagicMock()


@pytest.fixture
def rag_chain(mock_retriever, mock_generator):
    return RAGChain(
        retriever=mock_retriever,
        generator=mock_generator,
    )


@pytest.fixture
def sample_documents():
    return [
        Document(
            page_content="RAG combines retrieval with language generation.",
            metadata={
                "chunk_index": 0,
                "youtube_video_id": "Gfr50f6ZBvo",
                "start_time": 10.0,
                "end_time": 20.0,
                "score": 0.91,
            },
        ),
        Document(
            page_content="Retrieved context helps reduce hallucinations.",
            metadata={
                "chunk_index": 1,
                "youtube_video_id": "Gfr50f6ZBvo",
                "start_time": 20.0,
                "end_time": 30.0,
                "score": 0.85,
            },
        ),
    ]


def test_successful_rag_generation(
    rag_chain,
    mock_retriever,
    mock_generator,
    sample_documents,
):
    mock_retriever.retrieve.return_value = sample_documents
    mock_generator.generate.return_value = (
        "RAG uses retrieved information to generate grounded answers."
    )

    result = rag_chain.invoke(
        question="What is RAG?",
        video_id=1,
        user_id=7,
    )

    assert result["video_id"] == 1
    assert "RAG uses retrieved information" in result["answer"]
    assert len(result["citations"]) == 2

    mock_retriever.retrieve.assert_called_once_with(
        query="What is RAG?",
        video_id=1,
        user_id=7,
        top_k=None,
    )
    mock_generator.generate.assert_called_once()


def test_no_relevant_documents(
    rag_chain,
    mock_retriever,
    mock_generator,
):
    mock_retriever.retrieve.return_value = []

    result = rag_chain.invoke(
        question="What is RAG?",
        video_id=1,
        user_id=7,
    )

    assert result["video_id"] == 1
    assert result["citations"] == []
    assert "couldn't find relevant information" in result["answer"]

    mock_generator.generate.assert_not_called()


def test_citation_metadata_and_timestamp_url(
    rag_chain,
    mock_retriever,
    mock_generator,
    sample_documents,
):
    mock_retriever.retrieve.return_value = sample_documents
    mock_generator.generate.return_value = "Test answer."

    result = rag_chain.invoke(
        question="Explain RAG",
        video_id=1,
        user_id=7,
    )

    citation = result["citations"][0]

    assert citation["source"] == 1
    assert citation["youtube_video_id"] == "Gfr50f6ZBvo"
    assert citation["chunk_index"] == 0
    assert citation["start_time"] == 10.0
    assert citation["end_time"] == 20.0
    assert citation["score"] == 0.91
    assert citation["timestamp_url"] == (
        "https://www.youtube.com/watch?v=Gfr50f6ZBvo&t=10s"
    )


def test_question_and_history_are_stripped(
    rag_chain,
    mock_retriever,
    mock_generator,
    sample_documents,
):
    mock_retriever.retrieve.return_value = sample_documents
    mock_generator.generate.return_value = "Test answer."

    rag_chain.invoke(
        question="  What is RAG?  ",
        video_id=1,
        user_id=7,
        chat_history="  Previous question  ",
    )

    mock_retriever.retrieve.assert_called_once_with(
        query="What is RAG?",
        video_id=1,
        user_id=7,
        top_k=None,
    )

    prompt = mock_generator.generate.call_args.args[0]

    assert "Previous question" in prompt
    assert "  Previous question  " not in prompt
    assert "What is RAG?" in prompt


@pytest.mark.parametrize(
    "question",
    ["", "   ", None, 123],
)
def test_invalid_question(rag_chain, question):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_chain.invoke(
            question=question,
            video_id=1,
            user_id=7,
        )


@pytest.mark.parametrize(
    "video_id",
    [0, -1, True, None, "1"],
)
def test_invalid_video_id(rag_chain, video_id):
    with pytest.raises(
        ValueError,
        match="video_id must be a positive integer",
    ):
        rag_chain.invoke(
            question="What is RAG?",
            video_id=video_id,
            user_id=7,
        )


@pytest.mark.parametrize(
    "user_id",
    [None, 0, -1, True, False, "7", 7.5],
)
def test_invalid_user_id(rag_chain, mock_retriever, user_id):
    with pytest.raises(
        ValueError,
        match="user_id must be a positive integer",
    ):
        rag_chain.invoke(
            question="What is RAG?",
            video_id=1,
            user_id=user_id,
        )

    mock_retriever.retrieve.assert_not_called()


@pytest.mark.parametrize(
    "chat_history",
    [None, 123, []],
)
def test_invalid_chat_history(rag_chain, chat_history):
    with pytest.raises(
        ValueError,
        match="chat_history must be a string",
    ):
        rag_chain.invoke(
            question="What is RAG?",
            video_id=1,
            user_id=7,
            chat_history=chat_history,
        )


def test_custom_top_k(
    rag_chain,
    mock_retriever,
    mock_generator,
    sample_documents,
):
    mock_retriever.retrieve.return_value = sample_documents
    mock_generator.generate.return_value = "Test answer."

    rag_chain.invoke(
        question="What is RAG?",
        video_id=1,
        user_id=7,
        top_k=3,
    )

    mock_retriever.retrieve.assert_called_once_with(
        query="What is RAG?",
        video_id=1,
        user_id=7,
        top_k=3,
    )


def test_generator_error_propagates(
    rag_chain,
    mock_retriever,
    mock_generator,
    sample_documents,
):
    mock_retriever.retrieve.return_value = sample_documents
    mock_generator.generate.side_effect = RuntimeError("Gemini API error")

    with pytest.raises(RuntimeError, match="Gemini API error"):
        rag_chain.invoke(
            question="What is RAG?",
            video_id=1,
            user_id=7,
        )


def test_retriever_error_propagates(
    rag_chain,
    mock_retriever,
    mock_generator,
):
    mock_retriever.retrieve.side_effect = RuntimeError("Qdrant error")

    with pytest.raises(RuntimeError, match="Qdrant error"):
        rag_chain.invoke(
            question="What is RAG?",
            video_id=1,
            user_id=7,
        )

    mock_generator.generate.assert_not_called()
