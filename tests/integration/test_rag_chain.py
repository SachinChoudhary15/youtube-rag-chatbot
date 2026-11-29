
import uuid

import pytest
from langchain_core.documents import Document

from app.rag.chain import RAGChain
from app.rag.generator import AnswerGenerator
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
def youtube_video_id():
    return uuid.uuid4().hex[:11]


@pytest.fixture
def sample_documents():
    return [
        Document(
            page_content=(
                "Retrieval-Augmented Generation, also called RAG, "
                "combines information retrieval with language generation. "
                "It retrieves relevant documents before generating an answer."
            ),
            metadata={
                "chunk_index": 0,
                "start_time": 10.0,
                "end_time": 25.0,
            },
        ),
        Document(
            page_content=(
                "RAG improves language model responses by grounding them "
                "in external knowledge sources. This helps reduce "
                "hallucinations and improves factual accuracy."
            ),
            metadata={
                "chunk_index": 1,
                "start_time": 25.0,
                "end_time": 40.0,
            },
        ),
        Document(
            page_content=(
                "A typical RAG pipeline contains document ingestion, "
                "embedding generation, vector database retrieval, "
                "context construction, and language model generation."
            ),
            metadata={
                "chunk_index": 2,
                "start_time": 40.0,
                "end_time": 55.0,
            },
        ),
    ]


@pytest.fixture
def repository():
    create_collection()
    return VectorRepository()


@pytest.mark.integration
def test_real_rag_chain(
    repository,
    integration_video_id,
    integration_user_id,
    youtube_video_id,
    sample_documents,
):
    """Test the complete RAG pipeline using real external components."""

    retriever = VideoRetriever(vector_repository=repository)
    generator = AnswerGenerator()

    rag_chain = RAGChain(
        retriever=retriever,
        generator=generator,
    )

    try:
        # Step 1: Store transcript chunks in Qdrant.
        inserted_count = repository.upsert_chunks(
            documents=sample_documents,
            video_id=integration_video_id,
            youtube_video_id=youtube_video_id,
            user_id=integration_user_id,
        )

        assert inserted_count == len(sample_documents)

        # Step 2: Retrieve context and generate a Gemini answer.
        result = rag_chain.invoke(
            question="What is RAG and how does it reduce hallucinations?",
            video_id=integration_video_id,
            user_id=integration_user_id,
            chat_history="",
            top_k=3,
        )

        # Step 3: Validate the generated answer.
        assert isinstance(result, dict)
        assert result["video_id"] == integration_video_id
        assert isinstance(result["answer"], str)
        assert len(result["answer"].strip()) > 20

        # Step 4: Validate source citations.
        assert isinstance(result["citations"], list)
        assert len(result["citations"]) > 0

        for citation in result["citations"]:
            assert citation["youtube_video_id"] == youtube_video_id
            assert citation["start_time"] is not None
            assert citation["end_time"] is not None
            assert citation["timestamp_url"].startswith(
                "https://www.youtube.com/watch?v="
            )

        print("\nGenerated RAG answer:")
        print(result["answer"])

        print("\nRetrieved citations:")
        for citation in result["citations"]:
            print(citation)

    finally:
        # Remove only this user's test vectors.
        repository.delete_chunks_by_video_id(
            video_id=integration_video_id,
            user_id=integration_user_id,
        )
