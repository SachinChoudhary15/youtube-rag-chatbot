



import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.db.base import Base
from app.db.session import get_db
from app.db.models import User
from app.core.security import hash_password


@pytest.fixture
def auth_client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    yield TestClient(app)

    app.dependency_overrides.clear()
    engine.dispose()


def test_user_registration(auth_client):
    response = auth_client.post(
        "/auth/register",
        json={
            "email": "test@example.com",
            "password": "StrongPass123",
        },
    )

    assert response.status_code == 201
    assert response.json()["email"] == "test@example.com"
    assert response.json()["is_active"] is True
    assert "hashed_password" not in response.json()


def test_duplicate_registration(auth_client):
    payload = {
        "email": "duplicate@example.com",
        "password": "StrongPass123",
    }

    first_response = auth_client.post(
        "/auth/register",
        json=payload,
    )

    second_response = auth_client.post(
        "/auth/register",
        json=payload,
    )

    assert first_response.status_code == 201
    assert second_response.status_code == 409


def test_user_login(auth_client):
    auth_client.post(
        "/auth/register",
        json={
            "email": "login@example.com",
            "password": "StrongPass123",
        },
    )

    response = auth_client.post(
        "/auth/login",
        json={
            "email": "login@example.com",
            "password": "StrongPass123",
        },
    )

    assert response.status_code == 200

    data = response.json()
    assert data["token_type"] == "bearer"
    assert data["access_token"]

    from app.core.security import decode_access_token

    payload = decode_access_token(data["access_token"])
    assert payload["sub"] == "1"


def test_login_invalid_password(auth_client):
    auth_client.post(
        "/auth/register",
        json={
            "email": "wrong@example.com",
            "password": "StrongPass123",
        },
    )

    response = auth_client.post(
        "/auth/login",
        json={
            "email": "wrong@example.com",
            "password": "WrongPass123",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid email or password."


def test_inactive_user_login(auth_client):
    from app.db.session import SessionLocal

    # Use the overridden test database session
    db = next(app.dependency_overrides[get_db]())

    try:
        user = User(
            email="inactive@example.com",
            hashed_password=hash_password("StrongPass123"),
            is_active=False,
        )
        db.add(user)
        db.commit()
    finally:
        db.close()

    response = auth_client.post(
        "/auth/login",
        json={
            "email": "inactive@example.com",
            "password": "StrongPass123",
        },
    )

    assert response.status_code == 403
