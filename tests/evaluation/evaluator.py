
"""Evaluation runner for the YouTube RAG chatbot."""

from collections.abc import Sequence
from typing import Any

from tests.evaluation.metrics import (
    answer_relevance,
    context_precision,
    keyword_recall,
)


def evaluate_sample(
    sample: dict[str, Any],
    answer: str,
    retrieved_contexts: list[str],
) -> dict[str, Any]:
    """Evaluate a single RAG response using the configured metrics."""

    if not isinstance(sample, dict):
        raise ValueError("Sample must be a dictionary.")

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Answer cannot be empty.")

    if not isinstance(retrieved_contexts, list):
        raise ValueError("Retrieved contexts must be a list.")

    if not all(isinstance(context, str) for context in retrieved_contexts):
        raise ValueError("Every retrieved context must be a string.")

    sample_id = sample.get("id")
    question = sample.get("question")
    expected_keywords = sample.get("expected_keywords")

    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("Sample ID cannot be empty.")

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Sample question cannot be empty.")

    if not isinstance(expected_keywords, list):
        raise ValueError("Expected keywords must be a list.")

    if not all(
        isinstance(keyword, str) and keyword.strip()
        for keyword in expected_keywords
    ):
        raise ValueError("Every expected keyword must be a non-empty string.")

    return {
        "id": sample_id,
        "keyword_recall": keyword_recall(
            expected_keywords,
            answer,
        ),
        "answer_relevance": answer_relevance(
            question,
            answer,
        ),
        "context_precision": context_precision(
            expected_keywords,
            retrieved_contexts,
        ),
    }


def calculate_average_scores(
    results: Sequence[dict[str, Any]],
) -> dict[str, float]:
    """Calculate average scores across all evaluated samples."""

    if not results:
        raise ValueError("Evaluation results cannot be empty.")

    metric_names = (
        "keyword_recall",
        "answer_relevance",
        "context_precision",
    )

    average_scores = {}

    for metric in metric_names:
        scores = [result[metric] for result in results]
        average_scores[metric] = sum(scores) / len(scores)

    return average_scores


def evaluate_dataset(
    dataset: Sequence[dict[str, Any]],
    generated_answers: dict[str, str],
    retrieved_contexts: dict[str, list[str]],
) -> dict[str, Any]:
    """Evaluate a complete dataset and return an evaluation report."""

    if not isinstance(dataset, Sequence) or isinstance(dataset, (str, bytes)):
        raise ValueError("Dataset must be a sequence of samples.")

    if not dataset:
        raise ValueError("Evaluation dataset cannot be empty.")

    if not isinstance(generated_answers, dict):
        raise ValueError("Generated answers must be a dictionary.")

    if not isinstance(retrieved_contexts, dict):
        raise ValueError("Retrieved contexts must be a dictionary.")

    results = []
    processed_ids = set()

    for sample in dataset:
        if not isinstance(sample, dict):
            raise ValueError("Every dataset sample must be a dictionary.")

        sample_id = sample.get("id")

        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError("Every sample must have a valid ID.")

        if sample_id in processed_ids:
            raise ValueError(f"Duplicate sample ID: {sample_id}")

        processed_ids.add(sample_id)

        answer = generated_answers.get(sample_id)
        contexts = retrieved_contexts.get(sample_id)

        if answer is None:
            raise ValueError(
                f"Generated answer not found for sample: {sample_id}"
            )

        if contexts is None:
            raise ValueError(
                f"Retrieved contexts not found for sample: {sample_id}"
            )

        result = evaluate_sample(
            sample=sample,
            answer=answer,
            retrieved_contexts=contexts,
        )

        results.append(result)

    average_scores = calculate_average_scores(results)

    return {
        "total_samples": len(results),
        "average_scores": average_scores,
        "results": results,
    }
