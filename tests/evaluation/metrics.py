



"""Lightweight evaluation metrics for the YouTube RAG chatbot."""

from collections.abc import Sequence


def keyword_recall(
    expected_keywords: Sequence[str],
    answer: str,
) -> float:
    """Measure the proportion of expected keywords found in the answer."""

    if not isinstance(answer, str):
        raise ValueError("Answer must be a string.")

    if not expected_keywords:
        return 0.0

    normalized_answer = answer.casefold()

    matched_keywords = sum(
        1
        for keyword in expected_keywords
        if isinstance(keyword, str)
        and keyword.strip()
        and keyword.casefold() in normalized_answer
    )

    return matched_keywords / len(expected_keywords)


def answer_relevance(
    question: str,
    answer: str,
) -> float:
    """Estimate answer relevance using question-word overlap."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(answer, str):
        raise ValueError("Answer must be a string.")

    question_words = {
        word.casefold().strip(".,?!:;()[]{}")
        for word in question.split()
        if len(word.strip(".,?!:;()[]{}")) > 2
    }

    answer_words = {
        word.casefold().strip(".,?!:;()[]{}")
        for word in answer.split()
        if len(word.strip(".,?!:;()[]{}")) > 2
    }

    if not question_words:
        return 0.0

    return len(question_words & answer_words) / len(question_words)


def context_precision(
    expected_keywords: Sequence[str],
    retrieved_contexts: Sequence[str],
) -> float:
    """Estimate context relevance using expected keyword coverage."""

    if not expected_keywords:
        return 0.0

    if not retrieved_contexts:
        return 0.0

    valid_keywords = [
        keyword.casefold()
        for keyword in expected_keywords
        if isinstance(keyword, str) and keyword.strip()
    ]

    if not valid_keywords:
        return 0.0

    relevant_contexts = 0

    for context in retrieved_contexts:
        if not isinstance(context, str):
            raise ValueError("Every retrieved context must be a string.")

        normalized_context = context.casefold()

        if any(keyword in normalized_context for keyword in valid_keywords):
            relevant_contexts += 1

    return relevant_contexts / len(retrieved_contexts)
