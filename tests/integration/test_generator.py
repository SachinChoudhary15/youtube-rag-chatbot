



import pytest

from app.rag.generator import AnswerGenerator


@pytest.mark.integration
def test_real_gemini_generation():
    generator = AnswerGenerator()

    answer = generator.generate(
        "In two sentences, explain what Retrieval-Augmented Generation (RAG) is."
    )

    assert isinstance(answer, str)
    assert len(answer.strip()) > 20

    print("\nGemini response:")
    print(answer)
