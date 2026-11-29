
import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.db.base import Base
from app.db.session import get_db
from app.db.models import User, Video, ChatSession, ChatMessage
from app.core.security import hash_password, create_access_token


# TEST DATABASE

@pytest.fixture
def db():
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
    test_db = TestingSessionLocal()

    try:
        yield test_db
    finally:
        test_db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


# API CLIENT

@pytest.fixture
def client(db):
    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


# TEST USERS

@pytest.fixture
def test_user(db):
    user = User(
        email="test@example.com",
        hashed_password=hash_password("TestPassword123"),
        is_active=True,
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    return user


@pytest.fixture
def another_user(db):
    user = User(
        email="another@example.com",
        hashed_password=hash_password("AnotherPassword123"),
        is_active=True,
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    return user


# JWT AUTHENTICATION

@pytest.fixture
def auth_headers(test_user):
    token = create_access_token(user_id=test_user.id)

    return {
        "Authorization": f"Bearer {token}"
    }


@pytest.fixture
def another_user_headers(another_user):
    token = create_access_token(user_id=another_user.id)

    return {
        "Authorization": f"Bearer {token}"
    }


# TEST VIDEO AND SESSION

@pytest.fixture
def test_session(db, test_user):
    video = Video(
        user_id=test_user.id,
        youtube_video_id="test_video_123",
        title="Test RAG Video",
    )

    db.add(video)
    db.commit()
    db.refresh(video)

    session = ChatSession(
        video_id=video.id,
        session_name="Test Chat",
    )

    db.add(session)
    db.commit()
    db.refresh(session)

    return session


# CHAT API TESTS

def test_send_chat_message_success(
    client,
    auth_headers,
    test_session,
    test_user,
    db,
    monkeypatch,
):
    class FakeRAGChain:
        def invoke(self, **kwargs):
            assert kwargs["question"] == "What is RAG?"
            assert kwargs["video_id"] == test_session.video_id
            assert kwargs["user_id"] == test_user.id

            return {
                "answer": "RAG stands for Retrieval-Augmented Generation.",
                "citations": [],
                "video_id": test_session.video_id,
            }

    monkeypatch.setattr(
        "app.services.chat_service.RAGChain",
        FakeRAGChain,
    )

    response = client.post(
        f"/sessions/{test_session.id}/chat",
        headers=auth_headers,
        json={"question": "What is RAG?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == (
        "RAG stands for Retrieval-Augmented Generation."
    )
    assert data["session_id"] == test_session.id
    assert data["video_id"] == test_session.video_id
    assert data["citations"] == []

    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == test_session.id)
        .order_by(ChatMessage.id)
        .all()
    )

    assert len(messages) == 2
    assert messages[0].role == "user"
    assert messages[0].content == "What is RAG?"
    assert messages[1].role == "assistant"


def test_send_chat_message_missing_token(client, test_session):
    response = client.post(
        f"/sessions/{test_session.id}/chat",
        json={"question": "What is RAG?"},
    )

    assert response.status_code == 401


def test_send_chat_message_invalid_token(client, test_session):
    response = client.post(
        f"/sessions/{test_session.id}/chat",
        headers={"Authorization": "Bearer invalid-token"},
        json={"question": "What is RAG?"},
    )

    assert response.status_code == 401


def test_send_chat_message_other_user_denied(
    client,
    another_user_headers,
    test_session,
):
    response = client.post(
        f"/sessions/{test_session.id}/chat",
        headers=another_user_headers,
        json={"question": "What is RAG?"},
    )

    assert response.status_code == 404


def test_send_chat_message_invalid_session(
    client,
    auth_headers,
):
    response = client.post(
        "/sessions/99999/chat",
        headers=auth_headers,
        json={"question": "What is RAG?"},
    )

    assert response.status_code == 404


def test_send_chat_message_empty_question(
    client,
    auth_headers,
    test_session,
):
    response = client.post(
        f"/sessions/{test_session.id}/chat",
        headers=auth_headers,
        json={"question": "   "},
    )

    assert response.status_code == 422


# MESSAGE HISTORY TESTS

def test_get_chat_messages_success(
    client,
    auth_headers,
    test_session,
    db,
):
    messages = [
        ChatMessage(
            session_id=test_session.id,
            role="user",
            content="What is RAG?",
        ),
        ChatMessage(
            session_id=test_session.id,
            role="assistant",
            content="RAG stands for Retrieval-Augmented Generation.",
        ),
    ]

    db.add_all(messages)
    db.commit()

    response = client.get(
        f"/sessions/{test_session.id}/messages",
        headers=auth_headers,
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 2
    assert data[0]["role"] == "user"
    assert data[1]["role"] == "assistant"


def test_get_chat_messages_invalid_session(
    client,
    auth_headers,
):
    response = client.get(
        "/sessions/99999/messages",
        headers=auth_headers,
    )

    assert response.status_code == 404


def test_get_chat_messages_missing_token(client, test_session):
    response = client.get(
        f"/sessions/{test_session.id}/messages",
    )

    assert response.status_code == 401


def test_get_chat_messages_other_user_denied(
    client,
    another_user_headers,
    test_session,
):
    response = client.get(
        f"/sessions/{test_session.id}/messages",
        headers=another_user_headers,
    )

    assert response.status_code == 404


# CHAT SERVICE FAILURE TESTS

def test_rag_failure_does_not_save_user_message(
    db,
    test_user,
    test_session,
    monkeypatch,
):
    from app.services.chat_service import send_message_service
    from app.core.exceptions import RAGException

    class FakeRAGChain:
        def invoke(self, **kwargs):
            assert kwargs["user_id"] == test_user.id
            assert kwargs["video_id"] == test_session.video_id
            raise RuntimeError("Simulated Gemini failure")

    monkeypatch.setattr(
        "app.services.chat_service.RAGChain",
        FakeRAGChain,
    )

    with pytest.raises(RAGException):
        send_message_service(
            db=db,
            session_id=test_session.id,
            question="What is RAG?",
            user_id=test_user.id,
        )

    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == test_session.id)
        .all()
    )

    assert len(messages) == 0


def test_assistant_message_failure_rolls_back_user_message(
    db,
    test_user,
    test_session,
    monkeypatch,
):
    from app.services.chat_service import send_message_service

    class FakeRAGChain:
        def invoke(self, **kwargs):
            assert kwargs["user_id"] == test_user.id
            assert kwargs["video_id"] == test_session.video_id

            return {
                "answer": "RAG stands for Retrieval-Augmented Generation.",
                "citations": [],
                "video_id": test_session.video_id,
            }

    monkeypatch.setattr(
        "app.services.chat_service.RAGChain",
        FakeRAGChain,
    )

    original_create_message = (
        __import__(
            "app.services.chat_service",
            fromlist=["create_message_service"],
        ).create_message_service
    )

    def failing_create_message(**kwargs):
        if kwargs["sender"] == "assistant":
            raise RuntimeError("Simulated assistant message failure")

        return original_create_message(**kwargs)

    monkeypatch.setattr(
        "app.services.chat_service.create_message_service",
        failing_create_message,
    )

    with pytest.raises(RuntimeError):
        send_message_service(
            db=db,
            session_id=test_session.id,
            question="What is RAG?",
            user_id=test_user.id,
        )

    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == test_session.id)
        .all()
    )

    assert len(messages) == 0
