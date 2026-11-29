


import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import Video, ChatSession, ChatMessage
from app.db.repositories.message_repository import (
    create_message,
    get_message_by_id,
    get_messages_by_session_id,
    delete_message,
)


@pytest.fixture
def test_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()

    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def create_test_session(db):
    video = Video(
        youtube_video_id="test_video_123",
        title="Test Video"
    )
    db.add(video)
    db.commit()
    db.refresh(video)

    chat_session = ChatSession(
        video_id=video.id,
        session_name="Test Session",
    )
    db.add(chat_session)
    db.commit()
    db.refresh(chat_session)

    return chat_session


def test_create_message(test_db):
    chat_session = create_test_session(test_db)

    message = create_message(
        test_db,
        {
            "session_id": chat_session.id,
            "role": "user",
            "content": "Hello",
        },
    )

    assert message.id is not None
    assert message.session_id == chat_session.id
    assert message.role == "user"
    assert message.content == "Hello"


def test_get_message_by_id(test_db):
    chat_session = create_test_session(test_db)

    message = create_message(
        test_db,
        {
            "session_id": chat_session.id,
            "role": "user",
            "content": "Test message",
        },
    )

    result = get_message_by_id(test_db, message.id)

    assert result is not None
    assert result.id == message.id
    assert result.content == "Test message"


def test_get_message_by_id_not_found(test_db):
    result = get_message_by_id(test_db, 999)

    assert result is None


def test_get_messages_by_session_id(test_db):
    chat_session = create_test_session(test_db)

    create_message(
        test_db,
        {
            "session_id": chat_session.id,
            "role": "user",
            "content": "First message",
        },
    )

    create_message(
        test_db,
        {
            "session_id": chat_session.id,
            "role": "assistant",
            "content": "Second message",
        },
    )

    messages = get_messages_by_session_id(
        test_db,
        chat_session.id,
    )

    assert len(messages) == 2
    assert messages[0].content == "First message"
    assert messages[1].content == "Second message"


def test_get_messages_by_session_id_empty(test_db):
    chat_session = create_test_session(test_db)

    messages = get_messages_by_session_id(
        test_db,
        chat_session.id,
    )

    assert messages == []


def test_get_messages_by_session_id_chronological_order(test_db):
    chat_session = create_test_session(test_db)

    first = create_message(
        test_db,
        {
            "session_id": chat_session.id,
            "role": "user",
            "content": "First",
        },
    )

    second = create_message(
        test_db,
        {
            "session_id": chat_session.id,
            "role": "assistant",
            "content": "Second",
        },
    )

    messages = get_messages_by_session_id(
        test_db,
        chat_session.id,
    )

    assert messages[0].id == first.id
    assert messages[1].id == second.id


def test_delete_message(test_db):
    chat_session = create_test_session(test_db)

    message = create_message(
        test_db,
        {
            "session_id": chat_session.id,
            "role": "user",
            "content": "Delete this message",
        },
    )

    result = delete_message(test_db, message.id)

    assert result is True
    assert get_message_by_id(test_db, message.id) is None


def test_delete_message_not_found(test_db):
    result = delete_message(test_db, 999)

    assert result is False
