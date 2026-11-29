


import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import VideoStatus, User

from app.db.repositories.video_repository import (
    create_video,
    get_video_by_id,
    get_video_by_youtube_id,
    get_all_videos,
    update_video,
    delete_video,
)
from app.db.repositories.video_repository import (
    get_video_by_id_for_user,
    get_video_by_youtube_id_for_user,
    get_all_videos_for_user,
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

def test_create_video(test_db):
    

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

    new_video = create_video(db, video_data)

    assert new_video.id is not None
    assert new_video.youtube_video_id == video_data["youtube_video_id"]
    assert new_video.title == video_data["title"]
    assert new_video.description == video_data["description"]
    assert new_video.channel_title == video_data["channel_title"]
    assert new_video.status == video_data["status"]


def test_get_video_by_id(test_db):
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

    new_video = create_video(db, video_data)

    retrieved_video = get_video_by_id(db, new_video.id)

    assert retrieved_video is not None
    assert retrieved_video.id == new_video.id
    assert retrieved_video.youtube_video_id == new_video.youtube_video_id
    assert retrieved_video.title == new_video.title
    assert retrieved_video.description == new_video.description
    assert retrieved_video.channel_title == new_video.channel_title
    assert retrieved_video.status == new_video.status

def test_get_video_by_id_not_found(test_db):
    db = test_db
    retrieved_video = get_video_by_id(db, 999)
    assert retrieved_video is None

def test_get_video_by_youtube_id(test_db):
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

    new_video = create_video(db, video_data)

    retrieved_video = get_video_by_youtube_id(db, new_video.youtube_video_id)

    assert retrieved_video is not None
    assert retrieved_video.id == new_video.id
    assert retrieved_video.youtube_video_id == new_video.youtube_video_id
    assert retrieved_video.title == new_video.title
    assert retrieved_video.description == new_video.description
    assert retrieved_video.channel_title == new_video.channel_title
    assert retrieved_video.status == new_video.status


def test_get_video_by_youtube_id_not_found(test_db):
    db = test_db
    retrieved_video = get_video_by_youtube_id(db, "nonexistent_id")
    assert retrieved_video is None


def test_get_all_videos(test_db):
    db = test_db
    video_data1 = {
        "youtube_video_id": "abc123",
        "title": "Test Video 1",
        "description": "This is the first test video.",
        "channel_title": "Test Channel 1",
        "published_at": None,
        "thumbnail_url": None,
        "status": VideoStatus.PENDING,
    }

    video_data2 = {
        "youtube_video_id": "def456",
        "title": "Test Video 2",
        "description": "This is the second test video.",
        "channel_title": "Test Channel 2",
        "published_at": None,
        "thumbnail_url": None,
        "status": VideoStatus.PENDING,
    }

    create_video(db, video_data1)
    create_video(db, video_data2)

    all_videos = get_all_videos(db)

    assert len(all_videos) == 2

    video_ids = {video.youtube_video_id for video in all_videos}
    assert video_ids == {"abc123", "def456"}


def test_get_all_videos_empty(test_db):
    db = test_db
    all_videos = get_all_videos(db)
    assert len(all_videos) == 0

def test_update_video(test_db):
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

    new_video = create_video(db, video_data)

    update_data = {
        "title": "Updated Test Video",
        "description": "This is an updated test video.",
        "status": VideoStatus.PROCESSING,
    }

    updated_video = update_video(db, new_video.id, update_data)

    assert updated_video is not None
    assert updated_video.id == new_video.id
    assert updated_video.title == update_data["title"]
    assert updated_video.description == update_data["description"]
    assert updated_video.status == update_data["status"]

    retrieved_video = get_video_by_id(db, new_video.id)

    assert retrieved_video is not None
    assert retrieved_video.id == new_video.id
    assert retrieved_video.title == update_data["title"]
    assert retrieved_video.description == update_data["description"]
    assert retrieved_video.status == update_data["status"]


def test_update_video_not_found(test_db):
    db = test_db
    update_data = {
        "title": "Updated Test Video",
        "description": "This is an updated test video.",
        "status": VideoStatus.PROCESSING,
    }

    updated_video = update_video(db, 999, update_data)

    assert updated_video is None


def test_update_video_invalid_field(test_db):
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

    new_video = create_video(db, video_data)

    update_data = {
        "invalid_field": "Invalid Data",
    }

    with pytest.raises(ValueError) as exc_info:
        update_video(db, new_video.id, update_data)

    assert str(exc_info.value) == "Invalid update field: invalid_field"

def test_update_video_empty_data(test_db):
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

    new_video = create_video(db, video_data)

    update_data = {}

    updated_video = update_video(db, new_video.id, update_data)

    assert updated_video is not None
    assert updated_video.id == new_video.id
    assert updated_video.title == new_video.title
    assert updated_video.description == new_video.description
    assert updated_video.status == new_video.status

def test_delete_video(test_db):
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

    new_video = create_video(db, video_data)

    result = delete_video(db, new_video.id)

    retrieved_video = get_video_by_id(db, new_video.id)

    assert result is True
    assert retrieved_video is None


def test_delete_video_not_found(test_db):
    db = test_db
    result = delete_video(db, 999)
    assert result is False




def create_test_user(db, email):
    user = User(
        email=email,
        hashed_password="test-hashed-password",
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def test_get_video_by_id_for_user(test_db):
    db = test_db

    user1 = create_test_user(db, "user1@example.com")
    user2 = create_test_user(db, "user2@example.com")

    video = create_video(db, {
        "youtube_video_id": "abc123",
        "title": "User 1 Video",
        "user_id": user1.id,
    })

    assert get_video_by_id_for_user(
        db, video.id, user1.id
    ) is not None

    assert get_video_by_id_for_user(
        db, video.id, user2.id
    ) is None


def test_get_video_by_youtube_id_for_user(test_db):
    db = test_db

    user1 = create_test_user(db, "user1@example.com")
    user2 = create_test_user(db, "user2@example.com")

    video = create_video(db, {
        "youtube_video_id": "abc123",
        "title": "User 1 Video",
        "user_id": user1.id,
    })

    assert get_video_by_youtube_id_for_user(
        db, "abc123", user1.id
    ) is not None

    assert get_video_by_youtube_id_for_user(
        db, "abc123", user2.id
    ) is None


def test_get_all_videos_for_user(test_db):
    db = test_db

    user1 = create_test_user(db, "user1@example.com")
    user2 = create_test_user(db, "user2@example.com")

    create_video(db, {
        "youtube_video_id": "abc123",
        "title": "User 1 Video",
        "user_id": user1.id,
    })

    create_video(db, {
        "youtube_video_id": "def456",
        "title": "User 2 Video",
        "user_id": user2.id,
    })

    create_video(db, {
        "youtube_video_id": "ghi789",
        "title": "Legacy Video",
        "user_id": None,
    })

    user1_videos = get_all_videos_for_user(db, user1.id)
    user2_videos = get_all_videos_for_user(db, user2.id)

    assert len(user1_videos) == 1
    assert user1_videos[0].youtube_video_id == "abc123"

    assert len(user2_videos) == 1
    assert user2_videos[0].youtube_video_id == "def456"
