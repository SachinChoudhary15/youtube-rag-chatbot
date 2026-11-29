
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import User, Video, ChatSession, ChatMessage
from app.core.exceptions import (
    SessionNotFoundException,
    MessageNotFoundException,
)
from app.services.message_service import (
    create_message_service,
    get_message_service,
    get_messages_by_session_id_service,
    delete_message_service,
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


@pytest.fixture
def test_user(test_db):
    user = User(
        email="test@example.com",
        hashed_password="hashed_test_password",
        is_active=True,
    )
    test_db.add(user)
    test_db.commit()
    test_db.refresh(user)
    return user


@pytest.fixture
def another_user(test_db):
    user = User(
        email="another@example.com",
        hashed_password="hashed_test_password",
        is_active=True,
    )
    test_db.add(user)
    test_db.commit()
    test_db.refresh(user)
    return user


@pytest.fixture
def test_video(test_db, test_user):
    video = Video(
        user_id=test_user.id,
        youtube_video_id="test_youtube_id",
        title="Test Video Title",
    )
    test_db.add(video)
    test_db.commit()
    test_db.refresh(video)
    return video


@pytest.fixture
def test_session(test_db, test_video):
    session = ChatSession(
        video_id=test_video.id,
        session_name="Test Session",
    )
    test_db.add(session)
    test_db.commit()
    test_db.refresh(session)
    return session


@pytest.fixture
def test_message(test_db, test_session):
    message = ChatMessage(
        session_id=test_session.id,
        role="user",
        content="This is a test message.",
    )
    test_db.add(message)
    test_db.commit()
    test_db.refresh(message)
    return message


def test_create_message_service_success(
    test_db, test_user, test_session
):
    message = create_message_service(
        test_db,
        test_session.id,
        "Hello, how are you?",
        "user",
        test_user.id,
    )

    assert message.id is not None
    assert message.session_id == test_session.id
    assert message.role == "user"
    assert message.content == "Hello, how are you?"


def test_create_message_service_session_not_found(
    test_db, test_user
):
    with pytest.raises(SessionNotFoundException):
        create_message_service(
            test_db,
            999,
            "Test message",
            "user",
            test_user.id,
        )


def test_create_message_service_other_user_denied(
    test_db, another_user, test_session
):
    with pytest.raises(SessionNotFoundException):
        create_message_service(
            test_db,
            test_session.id,
            "Unauthorized message",
            "user",
            another_user.id,
        )


def test_get_message_service_success(
    test_db, test_user, test_message
):
    message = get_message_service(
        test_db,
        test_message.id,
        test_user.id,
    )

    assert message.id == test_message.id
    assert message.content == "This is a test message."
    assert message.role == "user"


def test_get_message_service_not_found(test_db, test_user):
    with pytest.raises(MessageNotFoundException):
        get_message_service(test_db, 999, test_user.id)



def test_get_message_service_other_user_denied(
    test_db, another_user, test_message
):
    with pytest.raises(SessionNotFoundException):
        get_message_service(
            test_db,
            test_message.id,
            another_user.id,
        )


def test_get_messages_by_session_id_service_success(
    test_db, test_user, test_session, test_message
):
    messages = get_messages_by_session_id_service(
        test_db,
        test_session.id,
        test_user.id,
    )

    assert len(messages) == 1
    assert messages[0].id == test_message.id
    assert messages[0].session_id == test_session.id


def test_get_messages_by_session_id_service_empty(
    test_db, test_user, test_session
):
    messages = get_messages_by_session_id_service(
        test_db,
        test_session.id,
        test_user.id,
    )

    assert messages == []


def test_get_messages_by_session_id_service_session_not_found(
    test_db, test_user
):
    with pytest.raises(SessionNotFoundException):
        get_messages_by_session_id_service(
            test_db, 999, test_user.id
        )


def test_get_messages_by_session_id_service_other_user_denied(
    test_db, another_user, test_session
):
    with pytest.raises(SessionNotFoundException):
        get_messages_by_session_id_service(
            test_db,
            test_session.id,
            another_user.id,
        )


def test_delete_message_service_success(
    test_db, test_user, test_message
):
    message_id = test_message.id

    result = delete_message_service(
        test_db,
        message_id,
        test_user.id,
    )

    assert result is True
    assert test_db.query(ChatMessage).filter(
        ChatMessage.id == message_id
    ).first() is None


def test_delete_message_service_not_found(test_db, test_user):
    with pytest.raises(MessageNotFoundException):
        delete_message_service(
            test_db, 999, test_user.id
        )


def test_delete_message_service_other_user_denied(
    test_db, another_user, test_message
):
    with pytest.raises(SessionNotFoundException):
        delete_message_service(
            test_db,
            test_message.id,
            another_user.id,
        )

    assert test_db.query(ChatMessage).filter(
        ChatMessage.id == test_message.id
    ).first() is not None