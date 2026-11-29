
"""Run end-to-end evaluation of the YouTube RAG chatbot."""

import argparse
import json
from pathlib import Path
from typing import Any

from app.rag.chain import RAGChain
from tests.evaluation.dataset import EVALUATION_DATASET
from tests.evaluation.evaluator import evaluate_dataset


def run_evaluation(video_id: int, user_id: int) -> dict[str, Any]:
    """Run the evaluation dataset against a user's indexed YouTube video."""

    if (
        not isinstance(video_id, int)
        or isinstance(video_id, bool)
        or video_id <= 0
    ):
        raise ValueError("video_id must be a positive integer.")

    if (
        not isinstance(user_id, int)
        or isinstance(user_id, bool)
        or user_id <= 0
    ):
        raise ValueError("user_id must be a positive integer.")

    rag_chain = RAGChain()

    generated_answers: dict[str, str] = {}
    retrieved_contexts: dict[str, list[str]] = {}

    print("\nStarting RAG evaluation...")
    print(f"Video ID: {video_id}")
    print(f"User ID: {user_id}")
    print(f"Total questions: {len(EVALUATION_DATASET)}")

    for index, sample in enumerate(EVALUATION_DATASET, start=1):
        sample_id = sample["id"]
        question = sample["question"]

        print(f"\n[{index}/{len(EVALUATION_DATASET)}] Evaluating: {sample_id}")
        print(f"Question: {question}")

        response = rag_chain.invoke(
            question=question,
            video_id=video_id,
            user_id=user_id,
        )

        answer = response["answer"]
        citations = response.get("citations", [])

        contexts = [
            citation["text"]
            for citation in citations
            if isinstance(citation.get("text"), str)
        ]

        generated_answers[sample_id] = answer
        retrieved_contexts[sample_id] = contexts

        print(f"Retrieved contexts: {len(contexts)}")
        print(f"Answer: {answer[:200]}...")

    report = evaluate_dataset(
        dataset=EVALUATION_DATASET,
        generated_answers=generated_answers,
        retrieved_contexts=retrieved_contexts,
    )

    report["video_id"] = video_id
    report["user_id"] = user_id

    return report


def save_evaluation_report(report: dict[str, Any]) -> Path:
    """Save the evaluation report as a JSON file."""

    report_directory = Path("reports")
    report_directory.mkdir(parents=True, exist_ok=True)

    report_path = report_directory / "evaluation_report.json"

    report_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    return report_path


def main() -> None:
    """Parse command-line arguments and run evaluation."""

    parser = argparse.ArgumentParser(
        description="Evaluate the YouTube RAG chatbot."
    )

    parser.add_argument(
        "--video-id",
        type=int,
        required=True,
        help="Internal database video ID of an ingested YouTube video.",
    )

    parser.add_argument(
        "--user-id",
        type=int,
        required=True,
        help="Internal database user ID who owns the video.",
    )

    args = parser.parse_args()

    report = run_evaluation(
        video_id=args.video_id,
        user_id=args.user_id,
    )

    report_path = save_evaluation_report(report)

    print("\n" + "=" * 55)
    print("RAG EVALUATION REPORT")
    print("=" * 55)

    print(f"Video ID: {report['video_id']}")
    print(f"User ID: {report['user_id']}")
    print(f"Total samples: {report['total_samples']}")

    print("\nAverage Scores:")

    for metric, score in report["average_scores"].items():
        print(f"{metric}: {score:.4f} ({score * 100:.2f}%)")

    print("\nIndividual Results:")

    for result in report["results"]:
        print(f"\nSample ID: {result['id']}")

        for metric in (
            "keyword_recall",
            "answer_relevance",
            "context_precision",
        ):
            print(f"{metric}: {result[metric]:.4f}")

    print(f"\nReport saved at: {report_path}")


if __name__ == "__main__":
    main()
