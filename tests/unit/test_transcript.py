


from unittest.mock import MagicMock, patch

import pytest

from app.core.config import settings
from app.ingestion.transcript import (
    fetch_transcript,
    normalize_transcript,
)


def test_normalize_transcript():
    transcript_data = [
        {
            "text": " Hello Python ",
            "start": 0.0,
            "duration": 3.5,
        },
        {
            "text": "Machine Learning",
            "start": 3.5,
            "duration": 4.0,
        },
    ]

    result = normalize_transcript(transcript_data)

    assert len(result) == 2
    assert result[0] == {
        "text": "Hello Python",
        "start": 0.0,
        "duration": 3.5,
        "end": 3.5,
    }
    assert result[1]["end"] == 7.5


def test_normalize_transcript_skips_empty_text():
    transcript_data = [
        {
            "text": "   ",
            "start": 0.0,
            "duration": 2.0,
        },
        {
            "text": "Hello World",
            "start": 2.0,
            "duration": 3.0,
        },
    ]

    result = normalize_transcript(transcript_data)

    assert len(result) == 1
    assert result[0]["text"] == "Hello World"


def test_normalize_transcript_empty_data():
    with pytest.raises(ValueError, match="Transcript contains no valid text segments"):
        normalize_transcript([])


def test_normalize_transcript_negative_start():
    transcript_data = [
        {
            "text": "Hello",
            "start": -1.0,
            "duration": 2.0,
        }
    ]

    with pytest.raises(ValueError, match="cannot be negative"):
        normalize_transcript(transcript_data)


def test_normalize_transcript_negative_duration():
    transcript_data = [
        {
            "text": "Hello",
            "start": 1.0,
            "duration": -2.0,
        }
    ]

    with pytest.raises(ValueError, match="cannot be negative"):
        normalize_transcript(transcript_data)


def test_fetch_transcript():
    mock_transcript = MagicMock()
    mock_transcript.to_raw_data.return_value = [
        {
            "text": "Hello Python",
            "start": 0.0,
            "duration": 3.5,
        }
    ]

    with patch(
        "app.ingestion.transcript.YouTubeTranscriptApi"
    ) as mock_api_class:

        mock_api = mock_api_class.return_value
        mock_api.fetch.return_value = mock_transcript

        result = fetch_transcript(
            video_id="Gfr50f6ZBvo",
            language="en",
        )

        mock_api.fetch.assert_called_once_with(
            "Gfr50f6ZBvo",
            languages=["en"],
        )

        assert len(result) == 1
        assert result[0]["text"] == "Hello Python"
        assert result[0]["end"] == 3.5


def test_fetch_transcript_uses_default_language():
    mock_transcript = MagicMock()
    mock_transcript.to_raw_data.return_value = [
        {
            "text": "Hello",
            "start": 0.0,
            "duration": 2.0,
        }
    ]

    with patch(
        "app.ingestion.transcript.YouTubeTranscriptApi"
    ) as mock_api_class:

        mock_api = mock_api_class.return_value
        mock_api.fetch.return_value = mock_transcript

        fetch_transcript("Gfr50f6ZBvo")

        mock_api.fetch.assert_called_once_with(
            "Gfr50f6ZBvo",
            languages=[settings.YOUTUBE_LANGUAGE],
        )


def test_fetch_transcript_empty_video_id():
    with patch(
        "app.ingestion.transcript.YouTubeTranscriptApi"
    ) as mock_api_class:

        with pytest.raises(
            ValueError,
            match="YouTube video ID cannot be empty",
        ):
            fetch_transcript("   ")

        mock_api_class.assert_not_called()
