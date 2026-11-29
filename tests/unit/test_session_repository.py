


import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import ChatSession, Video, VideoStatus

from app.db.repositories.session_repository import (
    create_session,
    get_session_by_id,
    get_sessions_by_video_id,
    update_session,
    delete_session,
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


def test_create_session(test_db):
    db = test_db

    # First, create a video to associate with the session
    video_data = {
        "youtube_video_id": "abc123",
        "title": "Test Video",
        "description": "This is a test video.",
        "channel_title": "Test Channel",
        "published_at": None,
        "thumbnail_url": None,
        "status": VideoStatus.PENDING,
    }
    new_video = Video(**video_data)
    db.add(new_video)
    db.commit()
    db.refresh(new_video)

    session_data = {
        "video_id": new_video.id,
        "session_name": "Test Session",
    }

    new_session = create_session(db, session_data)

    assert new_session.id is not None
    assert new_session.video_id == new_video.id
    assert new_session.session_name == "Test Session"



def test_get_session_by_id(test_db):
    db = test_db

    video_data = {
        "youtube_video_id": "abc123",
        "title": "Test Video",
        "description": "This is a test video.",
        "channel_title": "Test Channel",
        "published_at": None,
        "thumbnail_url": None,
        "status": VideoStatus.PENDING,
    }
    new_video = Video(**video_data)
    db.add(new_video)
    db.commit()
    db.refresh(new_video)

    session_data = {
        "video_id": new_video.id,
        "session_name": "Test Session",
    }

    new_session = create_session(db, session_data)

    retrieved_session = get_session_by_id(db, new_session.id)

    assert retrieved_session is not None
    assert retrieved_session.id == new_session.id
    assert retrieved_session.video_id == new_video.id
    assert retrieved_session.session_name == "Test Session"

def test_get_session_by_id_not_found(test_db):
    db = test_db
    retrieved_session = get_session_by_id(db, 999)
    assert retrieved_session is None



def test_get_sessions_by_video_id(test_db):
    db = test_db

    video_data = {
        "youtube_video_id": "abc123",
        "title": "Test Video",
        "description": "This is a test video.",
        "channel_title": "Test Channel",
        "published_at": None,
        "thumbnail_url": None,
        "status": VideoStatus.PENDING,
    }
    new_video = Video(**video_data)
    db.add(new_video)
    db.commit()
    db.refresh(new_video)

    session_data1 = {
        "video_id": new_video.id,
        "session_name": "Test Session 1",
    }

    session_data2 = {
        "video_id": new_video.id,
        "session_name": "Test Session 2",
    }

    create_session(db, session_data1)
    create_session(db, session_data2)

    sessions = get_sessions_by_video_id(db, new_video.id)
    session_names = {session.session_name for session in sessions}

    assert len(sessions) == 2
    assert session_names == {"Test Session 1", "Test Session 2"}


def test_get_sessions_by_video_id_empty(test_db):
    db = test_db

    video_data = {
        "youtube_video_id": "abc123",
        "title": "Test Video",
        "description": "This is a test video.",
        "channel_title": "Test Channel",
        "published_at": None,
        "thumbnail_url": None,
        "status": VideoStatus.PENDING,
    }

    new_video = Video(**video_data)
    db.add(new_video)
    db.commit()
    db.refresh(new_video)

    sessions = get_sessions_by_video_id(db, new_video.id)

    assert sessions == []


def test_update_session(test_db):
    db = test_db

    video_data = {
        "youtube_video_id": "abc123",
        "title": "Test Video",
        "description": "This is a test video.",
        "channel_title": "Test Channel",
        "published_at": None,
        "thumbnail_url": None,
        "status": VideoStatus.PENDING,
    }
    new_video = Video(**video_data)
    db.add(new_video)
    db.commit()
    db.refresh(new_video)

    session_data = {
        "video_id": new_video.id,
        "session_name": "Test Session",
    }

    new_session = create_session(db, session_data)

    update_data = {
        "session_name": "Updated Test Session",
    }

    updated_session = update_session(db, new_session.id, update_data)

    assert updated_session is not None
    assert updated_session.id == new_session.id
    assert updated_session.session_name == update_data["session_name"]

    retrieved_session = get_session_by_id(db, new_session.id)

    assert retrieved_session is not None
    assert retrieved_session.id == new_session.id
    assert retrieved_session.session_name == update_data["session_name"]



def test_update_session_not_found(test_db):
    db = test_db

    update_data = {
        "session_name": "Updated Test Session",
    }

    updated_session = update_session(db, 999, update_data)

    assert updated_session is None



def test_update_session_invalid_field(test_db):
    db = test_db

    video_data = {
        "youtube_video_id": "abc123",
        "title": "Test Video",
        "description": "This is a test video.",
        "channel_title": "Test Channel",
        "published_at": None,
        "thumbnail_url": None,
        "status": VideoStatus.PENDING,
    }
    new_video = Video(**video_data)
    db.add(new_video)
    db.commit()
    db.refresh(new_video)

    session_data = {
        "video_id": new_video.id,
        "session_name": "Test Session",
    }

    new_session = create_session(db, session_data)

    update_data = {
        "invalid_field": "Invalid Update",
    }

    with pytest.raises(ValueError) as exc_info:
        update_session(db, new_session.id, update_data)

    assert str(exc_info.value) == "Invalid update field: invalid_field"


def test_update_session_empty_data(test_db):
    db = test_db

    video_data = {
        "youtube_video_id": "abc123",
        "title": "Test Video",
        "description": "This is a test video.",
        "channel_title": "Test Channel",
        "published_at": None,
        "thumbnail_url": None,
        "status": VideoStatus.PENDING,
    }
    new_video = Video(**video_data)
    db.add(new_video)
    db.commit()
    db.refresh(new_video)

    session_data = {
        "video_id": new_video.id,
        "session_name": "Test Session",
    }

    new_session = create_session(db, session_data)

    update_data = {}

    updated_session = update_session(db, new_session.id, update_data)

    assert updated_session is not None
    assert updated_session.id == new_session.id
    assert updated_session.session_name == new_session.session_name

    retrieved_session = get_session_by_id(db, new_session.id)

    assert retrieved_session is not None
    assert retrieved_session.id == new_session.id
    assert retrieved_session.session_name == new_session.session_name




def test_delete_session(test_db):
    db = test_db

    video_data = {
        "youtube_video_id": "abc123",
        "title": "Test Video",
        "description": "This is a test video.",
        "channel_title": "Test Channel",
        "published_at": None,
        "thumbnail_url": None,
        "status": VideoStatus.PENDING,
    }
    new_video = Video(**video_data)
    db.add(new_video)
    db.commit()
    db.refresh(new_video)

    session_data = {
        "video_id": new_video.id,
        "session_name": "Test Session",
    }

    new_session = create_session(db, session_data)

    result = delete_session(db, new_session.id)

    retrieved_session = get_session_by_id(db, new_session.id)

    assert result is True
    assert retrieved_session is None




def test_delete_session_not_found(test_db):
    db = test_db

    result = delete_session(db, 999)

    assert result is False