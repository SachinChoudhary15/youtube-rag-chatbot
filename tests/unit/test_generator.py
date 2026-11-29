


from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.rag.generator import AnswerGenerator, get_llm


@pytest.fixture
def mock_llm():
    return MagicMock()


@pytest.fixture
def generator(mock_llm):
    return AnswerGenerator(llm=mock_llm)


def test_generate_success(generator, mock_llm):
    mock_llm.invoke.return_value = SimpleNamespace(
        content="Machine learning is a field of AI."
    )

    result = generator.generate("Explain machine learning.")

    assert result == "Machine learning is a field of AI."
    mock_llm.invoke.assert_called_once_with("Explain machine learning.")


def test_generate_strips_prompt_whitespace(generator, mock_llm):
    mock_llm.invoke.return_value = SimpleNamespace(content="Generated answer.")

    result = generator.generate("  Explain AI.  ")

    assert result == "Generated answer."
    mock_llm.invoke.assert_called_once_with("Explain AI.")


@pytest.mark.parametrize("prompt", ["", "   ", None, 123])
def test_generate_rejects_invalid_prompt(generator, mock_llm, prompt):
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        generator.generate(prompt)

    mock_llm.invoke.assert_not_called()


def test_generate_rejects_empty_response(generator, mock_llm):
    mock_llm.invoke.return_value = SimpleNamespace(content="   ")

    with pytest.raises(ValueError, match="Gemini returned an empty response"):
        generator.generate("Explain AI.")


def test_generate_rejects_none_response(generator, mock_llm):
    mock_llm.invoke.return_value = SimpleNamespace(content=None)

    with pytest.raises(ValueError, match="Gemini returned an empty response"):
        generator.generate("Explain AI.")


def test_generate_handles_list_response(generator, mock_llm):
    mock_llm.invoke.return_value = SimpleNamespace(
        content=[
            {"type": "text", "text": "Artificial intelligence"},
            {"type": "text", "text": " enables machines to perform tasks."},
        ]
    )

    result = generator.generate("Explain AI.")

    assert result == (
        "Artificial intelligence enables machines to perform tasks."
    )


def test_generate_propagates_llm_error(generator, mock_llm):
    mock_llm.invoke.side_effect = RuntimeError("Gemini API unavailable")

    with pytest.raises(RuntimeError, match="Gemini API unavailable"):
        generator.generate("Explain AI.")


def test_init_uses_injected_llm(mock_llm):
    result = AnswerGenerator(llm=mock_llm)

    assert result.llm is mock_llm


def test_get_llm_rejects_missing_api_key():
    get_llm.cache_clear()

    try:
        with patch("app.rag.generator.settings") as mock_settings:
            mock_settings.GEMINI_API_KEY = ""

            with pytest.raises(ValueError, match="GEMINI_API_KEY is not configured"):
                get_llm()
    finally:
        get_llm.cache_clear()


def test_get_llm_creates_and_caches_client():
    get_llm.cache_clear()

    try:
        with patch("app.rag.generator.settings") as mock_settings:
            mock_settings.GEMINI_API_KEY = "test-api-key"
            mock_settings.GEMINI_MODEL = "gemini-3.5-flash-lite"
            mock_settings.GEMINI_TEMPERATURE = 0.2
            mock_settings.GEMINI_MAX_OUTPUT_TOKENS = 2048

            with patch(
                "app.rag.generator.ChatGoogleGenerativeAI"
            ) as mock_chat:
                first = get_llm()
                second = get_llm()

                assert first is second
                mock_chat.assert_called_once_with(
                    model="gemini-3.5-flash-lite",
                    google_api_key="test-api-key",
                    temperature=0.2,
                    max_output_tokens=2048,
                    timeout=60,
                    max_retries=0,
                )
    finally:
        get_llm.cache_clear()
