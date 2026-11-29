

import pytest

from tests.evaluation.evaluator import (
    evaluate_sample,
    calculate_average_scores,
    evaluate_dataset,
)


# Test data

SAMPLE = {
    "id": "rag_001",
    "question": "What is Retrieval-Augmented Generation?",
    "expected_keywords": [
        "retrieval",
        "generation",
        "external information",
    ],
}

ANSWER = (
    "Retrieval-Augmented Generation combines retrieval "
    "with generation using external information."
)

CONTEXTS = [
    "RAG retrieves relevant external information.",
    "The language model uses retrieved information for generation.",
]


# evaluate_sample tests

def test_evaluate_sample_success():
    result = evaluate_sample(SAMPLE, ANSWER, CONTEXTS)

    assert result["id"] == "rag_001"
    assert result["keyword_recall"] == 1.0
    assert 0.0 <= result["answer_relevance"] <= 1.0
    assert 0.0 <= result["context_precision"] <= 1.0


def test_evaluate_sample_does_not_modify_original_sample():
    original_sample = SAMPLE.copy()

    evaluate_sample(SAMPLE, ANSWER, CONTEXTS)

    assert SAMPLE == original_sample


def test_evaluate_sample_invalid_sample():
    with pytest.raises(ValueError, match="Sample must be a dictionary"):
        evaluate_sample(None, ANSWER, CONTEXTS)


def test_evaluate_sample_empty_answer():
    with pytest.raises(ValueError, match="Answer cannot be empty"):
        evaluate_sample(SAMPLE, "", CONTEXTS)


def test_evaluate_sample_invalid_contexts():
    with pytest.raises(ValueError, match="Retrieved contexts must be a list"):
        evaluate_sample(SAMPLE, ANSWER, "invalid")


def test_evaluate_sample_non_string_context():
    with pytest.raises(
        ValueError,
        match="Every retrieved context must be a string",
    ):
        evaluate_sample(SAMPLE, ANSWER, ["valid context", None])


def test_evaluate_sample_missing_id():
    sample = {
        "question": "What is RAG?",
        "expected_keywords": ["retrieval"],
    }

    with pytest.raises(ValueError, match="Sample ID cannot be empty"):
        evaluate_sample(sample, ANSWER, CONTEXTS)


def test_evaluate_sample_missing_question():
    sample = {
        "id": "rag_001",
        "expected_keywords": ["retrieval"],
    }

    with pytest.raises(ValueError, match="Sample question cannot be empty"):
        evaluate_sample(sample, ANSWER, CONTEXTS)


def test_evaluate_sample_invalid_keywords():
    sample = {
        "id": "rag_001",
        "question": "What is RAG?",
        "expected_keywords": "retrieval",
    }

    with pytest.raises(ValueError, match="Expected keywords must be a list"):
        evaluate_sample(sample, ANSWER, CONTEXTS)


def test_evaluate_sample_empty_keyword():
    sample = {
        "id": "rag_001",
        "question": "What is RAG?",
        "expected_keywords": ["retrieval", ""],
    }

    with pytest.raises(
        ValueError,
        match="Every expected keyword must be a non-empty string",
    ):
        evaluate_sample(sample, ANSWER, CONTEXTS)


# calculate_average_scores tests

def test_calculate_average_scores_success():
    results = [
        {
            "keyword_recall": 1.0,
            "answer_relevance": 0.8,
            "context_precision": 0.6,
        },
        {
            "keyword_recall": 0.5,
            "answer_relevance": 0.6,
            "context_precision": 1.0,
        },
    ]

    scores = calculate_average_scores(results)

    assert scores["keyword_recall"] == pytest.approx(0.75)
    assert scores["answer_relevance"] == pytest.approx(0.7)
    assert scores["context_precision"] == pytest.approx(0.8)


def test_calculate_average_scores_single_result():
    results = [
        {
            "keyword_recall": 1.0,
            "answer_relevance": 0.5,
            "context_precision": 0.75,
        }
    ]

    scores = calculate_average_scores(results)

    assert scores["keyword_recall"] == 1.0
    assert scores["answer_relevance"] == 0.5
    assert scores["context_precision"] == 0.75


def test_calculate_average_scores_empty_results():
    with pytest.raises(
        ValueError,
        match="Evaluation results cannot be empty",
    ):
        calculate_average_scores([])


# evaluate_dataset tests

def test_evaluate_dataset_success():
    dataset = [
        SAMPLE,
        {
            "id": "rag_002",
            "question": "How does RAG reduce hallucinations?",
            "expected_keywords": ["external knowledge", "accuracy"],
        },
    ]

    generated_answers = {
        "rag_001": ANSWER,
        "rag_002": (
            "RAG uses external knowledge to improve factual accuracy."
        ),
    }

    retrieved_contexts = {
        "rag_001": CONTEXTS,
        "rag_002": [
            "External knowledge helps improve factual accuracy."
        ],
    }

    report = evaluate_dataset(
        dataset,
        generated_answers,
        retrieved_contexts,
    )

    assert report["total_samples"] == 2
    assert len(report["results"]) == 2

    assert set(report["average_scores"]) == {
        "keyword_recall",
        "answer_relevance",
        "context_precision",
    }


def test_evaluate_dataset_empty_dataset():
    with pytest.raises(
        ValueError,
        match="Evaluation dataset cannot be empty",
    ):
        evaluate_dataset([], {}, {})


def test_evaluate_dataset_invalid_dataset():
    with pytest.raises(
        ValueError,
        match="Dataset must be a sequence of samples",
    ):
        evaluate_dataset("invalid", {}, {})


def test_evaluate_dataset_invalid_generated_answers():
    with pytest.raises(
        ValueError,
        match="Generated answers must be a dictionary",
    ):
        evaluate_dataset([SAMPLE], [], {})


def test_evaluate_dataset_invalid_retrieved_contexts():
    with pytest.raises(
        ValueError,
        match="Retrieved contexts must be a dictionary",
    ):
        evaluate_dataset([SAMPLE], {"rag_001": ANSWER}, [])


def test_evaluate_dataset_missing_answer():
    with pytest.raises(
        ValueError,
        match="Generated answer not found for sample",
    ):
        evaluate_dataset(
            [SAMPLE],
            {},
            {"rag_001": CONTEXTS},
        )


def test_evaluate_dataset_missing_contexts():
    with pytest.raises(
        ValueError,
        match="Retrieved contexts not found for sample",
    ):
        evaluate_dataset(
            [SAMPLE],
            {"rag_001": ANSWER},
            {},
        )


def test_evaluate_dataset_duplicate_ids():
    dataset = [SAMPLE, SAMPLE]

    with pytest.raises(
        ValueError,
        match="Duplicate sample ID",
    ):
        evaluate_dataset(
            dataset,
            {"rag_001": ANSWER},
            {"rag_001": CONTEXTS},
        )
