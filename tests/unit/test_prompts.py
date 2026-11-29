


from app.rag.prompts import CHAT_PROMPT


def test_chat_prompt_variables():
    assert set(CHAT_PROMPT.input_variables) == {
        "chat_history",
        "context",
        "question",
    }


def test_chat_prompt_format():
    prompt = CHAT_PROMPT.format_messages(
        chat_history="User: Hello",
        context="Python is a programming language.",
        question="What is Python?",
    )

    assert len(prompt) == 2
    assert "What is Python?" in prompt[1].content
    assert "Python is a programming language." in prompt[1].content