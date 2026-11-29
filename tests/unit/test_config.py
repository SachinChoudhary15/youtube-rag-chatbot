
import pytest
from pydantic import ValidationError

from app.core.config import Settings


VALID_JWT_SECRET = "test-jwt-secret-for-unit-testing-123456789"


def create_settings(**overrides):
    config = {
        "_env_file": None,
        "JWT_SECRET_KEY": VALID_JWT_SECRET,
    }
    config.update(overrides)
    return Settings(**config)


def test_settings_load_successfully():
    config = create_settings()

    assert config.JWT_ALGORITHM == "HS256"
    assert config.ACCESS_TOKEN_EXPIRE_MINUTES == 30
    assert config.ENVIRONMENT == "development"


def test_jwt_secret_must_be_at_least_32_bytes():
    with pytest.raises(ValidationError):
        create_settings(JWT_SECRET_KEY="short-secret")


def test_jwt_secret_rejects_surrounding_whitespace():
    with pytest.raises(ValidationError):
        create_settings(JWT_SECRET_KEY="  " + VALID_JWT_SECRET)


def test_jwt_secret_accepts_valid_unicode_byte_length():
    config = create_settings(JWT_SECRET_KEY="é" * 16)

    assert len(config.JWT_SECRET_KEY.encode("utf-8")) == 32


def test_jwt_algorithm_only_allows_hs256():
    with pytest.raises(ValidationError):
        create_settings(JWT_ALGORITHM="HS512")


def test_token_expiry_must_be_at_least_one_minute():
    with pytest.raises(ValidationError):
        create_settings(ACCESS_TOKEN_EXPIRE_MINUTES=0)


def test_token_expiry_cannot_exceed_1440_minutes():
    with pytest.raises(ValidationError):
        create_settings(ACCESS_TOKEN_EXPIRE_MINUTES=1441)


def test_production_rejects_debug_mode():
    with pytest.raises(ValidationError):
        create_settings(
            ENVIRONMENT="production",
            DEBUG=True,
        )


def test_production_accepts_valid_security_configuration():
    config = create_settings(
        ENVIRONMENT="production",
        DEBUG=False,
    )

    assert config.ENVIRONMENT == "production"
    assert config.DEBUG is False
