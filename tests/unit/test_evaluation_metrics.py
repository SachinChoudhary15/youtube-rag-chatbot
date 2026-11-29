
import pytest

from tests.evaluation.metrics import (
    answer_relevance,
    context_precision,
    keyword_recall,
)


# keyword_recall tests

def test_keyword_recall_full_match():
    score = keyword_recall(
        ["retrieval", "generation", "embeddings"],
        "RAG uses retrieval, generation and embeddings.",
    )

    assert score == 1.0


def test_keyword_recall_partial_match():
    score = keyword_recall(
        ["retrieval", "generation", "embeddings"],
        "RAG uses retrieval and embeddings.",
    )

    assert score == pytest.approx(2 / 3)


def test_keyword_recall_no_match():
    score = keyword_recall(
        ["retrieval", "generation"],
        "RAG uses external knowledge.",
    )

    assert score == 0.0


def test_keyword_recall_empty_keywords():
    score = keyword_recall(
        [],
        "RAG uses retrieval and generation.",
    )

    assert score == 0.0


def test_keyword_recall_invalid_answer():
    with pytest.raises(ValueError, match="Answer must be a string"):
        keyword_recall(["retrieval"], None)


# answer_relevance tests

def test_answer_relevance_full_overlap():
    score = answer_relevance(
        "How does RAG reduce hallucinations?",
        "RAG reduces hallucinations using external knowledge.",
    )

    assert score == pytest.approx(0.4)


def test_answer_relevance_partial_overlap():
    score = answer_relevance(
        "How does RAG reduce hallucinations?",
        "RAG uses external knowledge.",
    )

    assert score == pytest.approx(0.2)


def test_answer_relevance_empty_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        answer_relevance("", "RAG uses retrieval.")


def test_answer_relevance_invalid_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        answer_relevance(None, "RAG uses retrieval.")


def test_answer_relevance_empty_answer():
    score = answer_relevance(
        "How does RAG work?",
        "",
    )

    assert score == 0.0


# context_precision tests

def test_context_precision_full_relevance():
    score = context_precision(
        ["retrieval", "generation"],
        [
            "RAG uses retrieval to find relevant information.",
            "The generation model creates the final answer.",
        ],
    )

    assert score == 1.0


def test_context_precision_partial_relevance():
    score = context_precision(
        ["retrieval", "generation"],
        [
            "RAG uses retrieval to find information.",
            "This is an unrelated paragraph.",
        ],
    )

    assert score == 0.5


def test_context_precision_no_relevant_context():
    score = context_precision(
        ["retrieval", "generation"],
        [
            "This paragraph discusses cooking.",
            "This paragraph discusses sports.",
        ],
    )

    assert score == 0.0


def test_context_precision_empty_contexts():
    score = context_precision(
        ["retrieval"],
        [],
    )

    assert score == 0.0


def test_context_precision_empty_keywords():
    score = context_precision(
        [],
        ["RAG uses retrieval."],
    )

    assert score == 0.0


def test_context_precision_invalid_context():
    with pytest.raises(
        ValueError,
        match="Every retrieved context must be a string",
    ):
        context_precision(
            ["retrieval"],
            [None],
        )
