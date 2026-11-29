


"""Evaluation dataset for the YouTube RAG chatbot."""

EVALUATION_DATASET = [
    {
        "id": "rag_001",
        "question": "What is Retrieval-Augmented Generation (RAG)?",
        "expected_answer": (
            "RAG combines information retrieval with language generation. "
            "It retrieves relevant external information before generating "
            "an answer."
        ),
        "expected_keywords": [
            "retrieval",
            "language generation",
            "external information",
        ],
        "category": "conceptual",
    },
    {
        "id": "rag_002",
        "question": "How does RAG reduce hallucinations?",
        "expected_answer": (
            "RAG grounds language model responses in relevant external "
            "knowledge, helping improve factual accuracy and reduce "
            "hallucinations."
        ),
        "expected_keywords": [
            "grounding",
            "external knowledge",
            "factual accuracy",
            "hallucinations",
        ],
        "category": "reasoning",
    },
    {
        "id": "rag_003",
        "question": "What are the main stages of a RAG pipeline?",
        "expected_answer": (
            "A typical RAG pipeline includes document ingestion, "
            "embedding generation, vector database retrieval, "
            "context construction, and language model generation."
        ),
        "expected_keywords": [
            "ingestion",
            "embeddings",
            "vector database",
            "retrieval",
            "generation",
        ],
        "category": "technical",
    },
]
