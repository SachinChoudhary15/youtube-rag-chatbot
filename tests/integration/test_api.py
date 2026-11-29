
import pytest

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app as fastapi_app
from app.core.security import (
    verify_api_key,
    hash_password,
    create_access_token,
)
from app.core.config import settings
from app.db.base import Base
from app.db.session import get_db
from app.db.models import User, IngestionJobStatus
import app.api.v1.endpoints.videos as videos_endpoint
from types import SimpleNamespace

import app.services.video_service as video_service


# Main Application Client
client = TestClient(fastapi_app)


# Basic API Tests
def test_root():
    response = client.get("/")
    assert response.status_code == 200


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


# Legacy API Key Dependency Tests
auth_app = FastAPI()


@auth_app.get("/protected")
async def protected_route(
    authenticated: bool = Depends(verify_api_key),
):
    return {"message": "Access granted"}


protected_client = TestClient(auth_app)


def test_protected_route_valid_api_key(monkeypatch):
    monkeypatch.setattr(
        settings,
        "APP_API_KEY",
        "correct-secret-key",
    )

    response = protected_client.get(
        "/protected",
        headers={"X-API-Key": "correct-secret-key"},
    )

    assert response.status_code == 200
    assert response.json() == {"message": "Access granted"}


def test_protected_route_missing_api_key(monkeypatch):
    monkeypatch.setattr(
        settings,
        "APP_API_KEY",
        "correct-secret-key",
    )

    response = protected_client.get("/protected")

    assert response.status_code == 401
    assert response.json()["detail"] == "API key is missing"


def test_protected_route_invalid_api_key(monkeypatch):
    monkeypatch.setattr(
        settings,
        "APP_API_KEY",
        "correct-secret-key",
    )

    response = protected_client.get(
        "/protected",
        headers={"X-API-Key": "wrong-secret-key"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid API key"


# Shared Test Database
@pytest.fixture
def test_session_factory():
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

    try:
        yield TestingSessionLocal
    finally:
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture
def video_client(test_session_factory, monkeypatch):
    """Create an isolated test client with a shared test database."""

    def override_get_db():
        db = test_session_factory()
        try:
            yield db
        finally:
            db.close()

    fastapi_app.dependency_overrides[get_db] = override_get_db

    # Prevent real ingestion during API tests.
    monkeypatch.setattr(
        videos_endpoint,
        "process_ingestion_job",
        lambda job_id: None,
    )

    yield TestClient(fastapi_app)

    fastapi_app.dependency_overrides.clear()


# JWT Authentication Fixtures
@pytest.fixture
def test_user(test_session_factory):
    db = test_session_factory()

    try:
        user = User(
            email="test@example.com",
            hashed_password=hash_password("TestPassword123"),
            is_active=True,
        )

        db.add(user)
        db.commit()
        db.refresh(user)

        return user.id
    finally:
        db.close()


@pytest.fixture
def auth_headers(test_user):
    token = create_access_token(user_id=test_user)

    return {
        "Authorization": f"Bearer {token}",
    }


@pytest.fixture
def another_user_headers(test_session_factory):
    db = test_session_factory()

    try:
        user = User(
            email="another@example.com",
            hashed_password=hash_password("AnotherPassword123"),
            is_active=True,
        )

        db.add(user)
        db.commit()
        db.refresh(user)

        token = create_access_token(user_id=user.id)

        return {
            "Authorization": f"Bearer {token}",
        }
    finally:
        db.close()


# Video API Tests
def test_create_video(video_client, auth_headers):
    response = video_client.post(
        "/videos",
        headers=auth_headers,
        json={
            "youtube_video_id": "testVideo123",
            "title": "Test YouTube Video",
        },
    )

    assert response.status_code == 201
    assert response.json()["youtube_video_id"] == "testVideo123"
    assert response.json()["title"] == "Test YouTube Video"


def test_video_ingestion_job_scheduled_only_once(
    video_client,
    auth_headers,
    monkeypatch,
):
    scheduled_jobs = []

    def mock_process_ingestion_job(job_id):
        scheduled_jobs.append(job_id)

    monkeypatch.setattr(
        videos_endpoint,
        "process_ingestion_job",
        mock_process_ingestion_job,
    )

    payload = {
        "youtube_video_id": "ingestionTest123",
        "title": "Ingestion Test Video",
    }

    first_response = video_client.post(
        "/videos",
        headers=auth_headers,
        json=payload,
    )

    assert first_response.status_code == 201
    assert len(scheduled_jobs) == 1
    assert scheduled_jobs[0] > 0

    second_response = video_client.post(
        "/videos",
        headers=auth_headers,
        json=payload,
    )

    assert second_response.status_code == 201
    assert second_response.json()["id"] == first_response.json()["id"]
    assert len(scheduled_jobs) == 1


def test_get_all_videos(video_client, auth_headers):
    video_client.post(
        "/videos",
        headers=auth_headers,
        json={
            "youtube_video_id": "testVideo456",
            "title": "Another Test Video",
        },
    )

    response = video_client.get(
        "/videos",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_get_video_by_id(video_client, auth_headers):
    create_response = video_client.post(
        "/videos",
        headers=auth_headers,
        json={
            "youtube_video_id": "testVideo789",
            "title": "Video Details Test",
        },
    )

    assert create_response.status_code == 201

    video_id = create_response.json()["id"]

    response = video_client.get(
        f"/videos/{video_id}",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json()["id"] == video_id


def test_get_nonexistent_video(video_client, auth_headers):
    response = video_client.get(
        "/videos/99999",
        headers=auth_headers,
    )

    assert response.status_code == 404


def test_another_user_cannot_access_video(
    video_client,
    auth_headers,
    another_user_headers,
):
    create_response = video_client.post(
        "/videos",
        headers=auth_headers,
        json={
            "youtube_video_id": "privateVideo123",
            "title": "Private Video",
        },
    )

    assert create_response.status_code == 201

    video_id = create_response.json()["id"]

    response = video_client.get(
        f"/videos/{video_id}",
        headers=another_user_headers,
    )

    assert response.status_code == 404


def test_another_user_cannot_list_videos(
    video_client,
    auth_headers,
    another_user_headers,
):
    video_client.post(
        "/videos",
        headers=auth_headers,
        json={
            "youtube_video_id": "privateListVideo",
            "title": "Private List Video",
        },
    )

    response = video_client.get(
        "/videos",
        headers=another_user_headers,
    )

    assert response.status_code == 200
    assert response.json() == []


def test_delete_video(video_client, auth_headers, monkeypatch):
    create_response = video_client.post(
        "/videos",
        headers=auth_headers,
        json={
            "youtube_video_id": "deleteVideo123",
            "title": "Video To Delete",
        },
    )

    assert create_response.status_code == 201

    video_id = create_response.json()["id"]

    monkeypatch.setattr(
        video_service.job_repository,
        "get_jobs_by_video_id",
        lambda db, video_id: [
            SimpleNamespace(status=IngestionJobStatus.COMPLETED)
        ],
    )

    class FakeVectorRepository:
        def __init__(self, load_embedding_model=True):
            pass

        def delete_chunks_by_video_id(self, video_id, user_id):
            return None

    monkeypatch.setattr(
        video_service,
        "VectorRepository",
        FakeVectorRepository,
    )

    response = video_client.delete(
        f"/videos/{video_id}",
        headers=auth_headers,
    )

    assert response.status_code == 204

    get_response = video_client.get(
        f"/videos/{video_id}",
        headers=auth_headers,
    )

    assert get_response.status_code == 404


def test_delete_video_while_ingestion_pending(
    video_client,
    auth_headers,
    monkeypatch,
):
    create_response = video_client.post(
        "/videos",
        headers=auth_headers,
        json={
            "youtube_video_id": "pendingDelete123",
            "title": "Pending Video",
        },
    )

    assert create_response.status_code == 201
    video_id = create_response.json()["id"]

    monkeypatch.setattr(
        video_service.job_repository,
        "get_jobs_by_video_id",
        lambda db, video_id: [
            SimpleNamespace(status=IngestionJobStatus.PENDING)
        ],
    )

    response = video_client.delete(
        f"/videos/{video_id}",
        headers=auth_headers,
    )

    assert response.status_code == 409
    assert "ingestion is pending or processing" in response.json()["detail"]

    get_response = video_client.get(
        f"/videos/{video_id}",
        headers=auth_headers,
    )

    assert get_response.status_code == 200


def test_videos_api_missing_access_token(video_client):
    response = video_client.get("/videos")
    assert response.status_code == 401


# Session API Tests
def create_test_video(video_client, auth_headers):
    response = video_client.post(
        "/videos",
        headers=auth_headers,
        json={
            "youtube_video_id": "sessionTestVideo",
            "title": "Session Test Video",
        },
    )

    assert response.status_code == 201
    return response.json()["id"]


def create_test_session(video_client, auth_headers):
    video_id = create_test_video(video_client, auth_headers)

    response = video_client.post(
        "/sessions",
        headers=auth_headers,
        json={
            "video_id": video_id,
            "session_name": "Test Chat Session",
        },
    )

    assert response.status_code == 201
    return video_id, response.json()["id"]


def test_create_session(video_client, auth_headers):
    video_id = create_test_video(video_client, auth_headers)

    response = video_client.post(
        "/sessions",
        headers=auth_headers,
        json={
            "video_id": video_id,
            "session_name": "My First Chat",
        },
    )

    assert response.status_code == 201
    assert response.json()["video_id"] == video_id
    assert response.json()["session_name"] == "My First Chat"


def test_create_session_invalid_video(video_client, auth_headers):
    response = video_client.post(
        "/sessions",
        headers=auth_headers,
        json={
            "video_id": 99999,
            "session_name": "Invalid Video Session",
        },
    )

    assert response.status_code == 404


def test_get_video_sessions(video_client, auth_headers):
    video_id, session_id = create_test_session(
        video_client,
        auth_headers,
    )

    response = video_client.get(
        f"/videos/{video_id}/sessions",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["id"] == session_id


def test_get_session_by_id(video_client, auth_headers):
    _, session_id = create_test_session(
        video_client,
        auth_headers,
    )

    response = video_client.get(
        f"/sessions/{session_id}",
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json()["id"] == session_id
    assert response.json()["session_name"] == "Test Chat Session"


def test_update_session(video_client, auth_headers):
    _, session_id = create_test_session(
        video_client,
        auth_headers,
    )

    response = video_client.patch(
        f"/sessions/{session_id}",
        headers=auth_headers,
        json={
            "session_name": "Updated Chat Name",
        },
    )

    assert response.status_code == 200
    assert response.json()["session_name"] == "Updated Chat Name"


def test_delete_session(video_client, auth_headers):
    _, session_id = create_test_session(
        video_client,
        auth_headers,
    )

    response = video_client.delete(
        f"/sessions/{session_id}",
        headers=auth_headers,
    )

    assert response.status_code == 204

    get_response = video_client.get(
        f"/sessions/{session_id}",
        headers=auth_headers,
    )

    assert get_response.status_code == 404


def test_another_user_cannot_access_session(
    video_client,
    auth_headers,
    another_user_headers,
):
    _, session_id = create_test_session(
        video_client,
        auth_headers,
    )

    response = video_client.get(
        f"/sessions/{session_id}",
        headers=another_user_headers,
    )

    assert response.status_code == 404


def test_sessions_api_missing_access_token(video_client):
    response = video_client.get("/sessions/99999")
    assert response.status_code == 401
