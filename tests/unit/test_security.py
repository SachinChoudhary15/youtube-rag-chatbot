
import pytest
from fastapi import HTTPException

from app.core.security import get_api_key

from app.core.config import settings
from app.core.security import verify_api_key
from app.core.security import validate_api_key
from app.core.security import mask_sensitive_data

def test_get_api_key_missing():

    with pytest.raises(HTTPException) as exc_info:
        get_api_key(api_key=None)

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "API key is missing"


def test_get_api_key_empty():

    with pytest.raises(HTTPException) as exc_info:
        get_api_key(api_key="")

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "API key is missing"

def test_get_api_key_whitespace():

    with pytest.raises(HTTPException) as exc_info:
        get_api_key(api_key="   ")

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "API key is missing"

def test_verify_api_key_invalid(monkeypatch):
    monkeypatch.setattr(settings, "APP_API_KEY", "correct-secret-key")

    with pytest.raises(HTTPException) as exc_info:
        verify_api_key(api_key="wrong-secret-key")

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Invalid API key"


def test_verify_api_key_valid(monkeypatch):
    monkeypatch.setattr(settings, "APP_API_KEY", "correct-secret-key")

    result = verify_api_key(api_key="correct-secret-key")

    assert result is True

def test_validate_api_key_not_configured(monkeypatch):
    monkeypatch.setattr(settings, "APP_API_KEY", None)

    with pytest.raises(HTTPException) as exc_info:
        validate_api_key()

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "API authentication is not configured"

    monkeypatch.setattr(settings, "APP_API_KEY", "")

    with pytest.raises(HTTPException) as exc_info:
        validate_api_key()

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "API authentication is not configured"

    monkeypatch.setattr(settings, "APP_API_KEY", "   ")

    with pytest.raises(HTTPException) as exc_info:
        validate_api_key()

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "API authentication is not configured"
    
def test_validate_api_key_configured(monkeypatch):
    monkeypatch.setattr(settings, "APP_API_KEY", "some-secret-key")

    result = validate_api_key()

    assert result is True

def test_mask_sensitive_data_normal_string():
    assert mask_sensitive_data("my-secret-key") == "my-s*****-key"

def test_mask_sensitive_data_short_string():
    assert mask_sensitive_data("password") == "********"

def test_mask_sensitive_data_empty_string():
    assert mask_sensitive_data("") == ""