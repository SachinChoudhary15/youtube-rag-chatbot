


import pytest

from app.ingestion.preprocessing import (
    clean_transcript_text,
    preprocess_transcript,
)


def test_clean_transcript_text():
    text = "  Hello   Python  "

    result = clean_transcript_text(text)

    assert result == "Hello Python"


def test_clean_transcript_newlines():
    text = "Hello\n\nPython\tProgramming"

    result = clean_transcript_text(text)

    assert result == "Hello Python Programming"


def test_clean_transcript_empty_text():
    result = clean_transcript_text("   ")

    assert result == ""


def test_clean_transcript_removes_control_characters():
    text = "Hello\x00Python\x07"

    result = clean_transcript_text(text)

    assert result == "HelloPython"


def test_clean_transcript_invalid_type():
    with pytest.raises(TypeError, match="Transcript text must be a string"):
        clean_transcript_text(123)


def test_preprocess_transcript():
    transcript = [
        {
            "text": "  Hello   Python ",
            "start": 0.0,
            "duration": 3.0,
            "end": 3.0,
        },
        {
            "text": "Machine   Learning",
            "start": 3.0,
            "duration": 4.0,
            "end": 7.0,
        },
    ]

    result = preprocess_transcript(transcript)

    assert len(result) == 2
    assert result[0]["text"] == "Hello Python"
    assert result[1]["text"] == "Machine Learning"


def test_preprocess_transcript_preserves_timestamps():
    transcript = [
        {
            "text": "Hello Python",
            "start": 0.0,
            "duration": 3.0,
            "end": 3.0,
        }
    ]

    result = preprocess_transcript(transcript)

    assert result[0]["start"] == 0.0
    assert result[0]["duration"] == 3.0
    assert result[0]["end"] == 3.0


def test_preprocess_transcript_skips_empty_segments():
    transcript = [
        {
            "text": "   ",
            "start": 0.0,
            "duration": 2.0,
            "end": 2.0,
        },
        {
            "text": "Hello Python",
            "start": 2.0,
            "duration": 3.0,
            "end": 5.0,
        },
    ]

    result = preprocess_transcript(transcript)

    assert len(result) == 1
    assert result[0]["text"] == "Hello Python"


def test_preprocess_empty_transcript():
    result = preprocess_transcript([])

    assert result == []


def test_preprocess_invalid_input():
    with pytest.raises(TypeError, match="must be a list"):
        preprocess_transcript("invalid")


def test_preprocess_invalid_segment():
    with pytest.raises(TypeError, match="must be a dictionary"):
        preprocess_transcript(["invalid"])
