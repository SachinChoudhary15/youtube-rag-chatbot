
import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import User, Video, ChatSession
from app.core.exceptions import (
    SessionNotFoundException,
    VideoNotFoundException,
)
from app.services.session_service import (
    create_session_service,
    get_session_service,
    get_sessions_by_video_id_service,
    update_session_service,
    delete_session_service,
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


def test_create_session_service_success(test_db, test_user, test_video):
    session = create_session_service(
        test_db,
        test_video.id,
        "New Test Session",
        test_user.id,
    )

    assert session.id is not None
    assert session.video_id == test_video.id
    assert session.session_name == "New Test Session"


def test_create_session_service_video_not_found(test_db, test_user):
    with pytest.raises(VideoNotFoundException):
        create_session_service(
            test_db,
            999,
            "New Test Session",
            test_user.id,
        )


def test_create_session_service_other_user_video_denied(
    test_db, another_user, test_video
):
    with pytest.raises(VideoNotFoundException):
        create_session_service(
            test_db,
            test_video.id,
            "Unauthorized Session",
            another_user.id,
        )


def test_get_session_service_success(test_db, test_user, test_session):
    session = get_session_service(test_db, test_session.id, test_user.id)

    assert session.id == test_session.id
    assert session.session_name == "Test Session"


def test_get_session_service_not_found(test_db, test_user):
    with pytest.raises(SessionNotFoundException):
        get_session_service(test_db, 999, test_user.id)


def test_get_session_service_other_user_denied(
    test_db, another_user, test_session
):
    with pytest.raises(SessionNotFoundException):
        get_session_service(test_db, test_session.id, another_user.id)


def test_get_sessions_by_video_id_service_success(
    test_db, test_user, test_video, test_session
):
    sessions = get_sessions_by_video_id_service(
        test_db,
        test_video.id,
        test_user.id,
    )

    assert len(sessions) == 1
    assert sessions[0].id == test_session.id
    assert sessions[0].video_id == test_video.id


def test_get_sessions_by_video_id_service_empty(
    test_db, test_user, test_video
):
    sessions = get_sessions_by_video_id_service(
        test_db,
        test_video.id,
        test_user.id,
    )

    assert sessions == []


def test_get_sessions_by_video_id_service_video_not_found(
    test_db, test_user
):
    with pytest.raises(VideoNotFoundException):
        get_sessions_by_video_id_service(test_db, 999, test_user.id)


def test_get_sessions_by_video_id_service_other_user_denied(
    test_db, another_user, test_video
):
    with pytest.raises(VideoNotFoundException):
        get_sessions_by_video_id_service(
            test_db,
            test_video.id,
            another_user.id,
        )


def test_update_session_service_success(test_db, test_user, test_session):
    updated_session = update_session_service(
        test_db,
        test_session.id,
        {"session_name": "Updated Session"},
        test_user.id,
    )

    assert updated_session.id == test_session.id
    assert updated_session.session_name == "Updated Session"


def test_update_session_service_not_found(test_db, test_user):
    with pytest.raises(SessionNotFoundException):
        update_session_service(
            test_db,
            999,
            {"session_name": "Updated Session"},
            test_user.id,
        )


def test_update_session_service_other_user_denied(
    test_db, another_user, test_session
):
    with pytest.raises(SessionNotFoundException):
        update_session_service(
            test_db,
            test_session.id,
            {"session_name": "Unauthorized Update"},
            another_user.id,
        )

    test_db.refresh(test_session)
    assert test_session.session_name == "Test Session"


def test_delete_session_service_success(test_db, test_user, test_session):
    session_id = test_session.id

    result = delete_session_service(test_db, session_id, test_user.id)

    assert result is True
    assert test_db.query(ChatSession).filter(
        ChatSession.id == session_id
    ).first() is None


def test_delete_session_service_not_found(test_db, test_user):
    with pytest.raises(SessionNotFoundException):
        delete_session_service(test_db, 999, test_user.id)


def test_delete_session_service_other_user_denied(
    test_db, another_user, test_session
):
    with pytest.raises(SessionNotFoundException):
        delete_session_service(
            test_db,
            test_session.id,
            another_user.id,
        )

    assert test_db.query(ChatSession).filter(
        ChatSession.id == test_session.id
    ).first() is not None
