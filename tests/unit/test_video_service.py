
import pytest
from unittest.mock import MagicMock

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import Video, User
from app.core.exceptions import VideoNotFoundException
from app.services.video_service import (
    create_video_service,
    get_video_service,
    get_video_by_youtube_id_service,
    get_all_videos_service,
    update_video_service,
    delete_video_service,
)


@pytest.fixture
def test_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    testing_session_local = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    Base.metadata.create_all(bind=engine)
    db = testing_session_local()

    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def create_test_user(db, email="user@example.com"):
    user = User(
        email=email,
        hashed_password="test-hashed-password",
        is_active=True,
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    return user


def mock_vector_repository(monkeypatch):
    mock_vector_repo = MagicMock()

    monkeypatch.setattr(
        "app.services.video_service.VectorRepository",
        lambda **kwargs: mock_vector_repo,
    )

    return mock_vector_repo


# CREATE VIDEO TESTS
def test_create_video_service_creates_new_video(test_db):
    user = create_test_user(test_db)

    youtube_video_id = "test_youtube_id"
    title = "Test Video Title"

    video = create_video_service(
        test_db,
        youtube_video_id,
        title,
        user.id,
    )

    assert video.youtube_video_id == youtube_video_id
    assert video.title == title
    assert video.user_id == user.id

    saved_video = (
        test_db.query(Video)
        .filter(
            Video.youtube_video_id == youtube_video_id,
            Video.user_id == user.id,
        )
        .first()
    )

    assert saved_video is not None


def test_duplicate_video_creation_returns_existing_video(test_db):
    user = create_test_user(test_db)

    youtube_video_id = "test_youtube_id"
    title = "Test Video Title"

    existing_video = create_video_service(
        test_db,
        youtube_video_id,
        title,
        user.id,
    )

    video = create_video_service(
        test_db,
        youtube_video_id,
        title,
        user.id,
    )

    assert video.id == existing_video.id
    assert video.youtube_video_id == youtube_video_id
    assert video.title == title
    assert video.user_id == user.id

    video_count = (
        test_db.query(Video)
        .filter(
            Video.youtube_video_id == youtube_video_id,
            Video.user_id == user.id,
        )
        .count()
    )

    assert video_count == 1


def test_users_can_add_same_youtube_video(test_db):
    user1 = create_test_user(test_db, "user1@example.com")
    user2 = create_test_user(test_db, "user2@example.com")

    video1 = create_video_service(
        test_db,
        "youtube123",
        "Video 1",
        user1.id,
    )

    video2 = create_video_service(
        test_db,
        "youtube123",
        "Video 2",
        user2.id,
    )

    assert video1.id != video2.id
    assert video1.user_id == user1.id
    assert video2.user_id == user2.id


# GET VIDEO BY DATABASE ID TESTS
def test_get_video_service_success(test_db):
    user = create_test_user(test_db)

    youtube_video_id = "test_youtube_id"
    title = "Test Video Title"

    created_video = create_video_service(
        test_db,
        youtube_video_id,
        title,
        user.id,
    )

    retrieved_video = get_video_service(
        test_db,
        created_video.id,
        user.id,
    )

    assert retrieved_video.id == created_video.id
    assert retrieved_video.youtube_video_id == youtube_video_id
    assert retrieved_video.title == title
    assert retrieved_video.user_id == user.id


def test_get_video_service_not_found(test_db):
    user = create_test_user(test_db)

    with pytest.raises(VideoNotFoundException):
        get_video_service(
            test_db,
            999,
            user.id,
        )


def test_user_cannot_access_another_users_video(test_db):
    user1 = create_test_user(test_db, "user1@example.com")
    user2 = create_test_user(test_db, "user2@example.com")

    video = create_video_service(
        test_db,
        "youtube123",
        "User 1 Video",
        user1.id,
    )

    with pytest.raises(VideoNotFoundException):
        get_video_service(
            test_db,
            video.id,
            user2.id,
        )


# GET VIDEO BY YOUTUBE ID TESTS
def test_get_video_by_youtube_id_service_success(test_db):
    user = create_test_user(test_db)

    youtube_video_id = "test_youtube_id"
    title = "Test Video Title"

    created_video = create_video_service(
        test_db,
        youtube_video_id,
        title,
        user.id,
    )

    retrieved_video = get_video_by_youtube_id_service(
        test_db,
        youtube_video_id,
        user.id,
    )

    assert retrieved_video.id == created_video.id
    assert retrieved_video.youtube_video_id == youtube_video_id
    assert retrieved_video.title == title
    assert retrieved_video.user_id == user.id


def test_get_video_by_youtube_id_service_not_found(test_db):
    user = create_test_user(test_db)

    with pytest.raises(VideoNotFoundException):
        get_video_by_youtube_id_service(
            test_db,
            "non_existent_id",
            user.id,
        )


def test_user_cannot_get_another_users_video_by_youtube_id(test_db):
    user1 = create_test_user(test_db, "user1@example.com")
    user2 = create_test_user(test_db, "user2@example.com")

    create_video_service(
        test_db,
        "youtube123",
        "User 1 Video",
        user1.id,
    )

    with pytest.raises(VideoNotFoundException):
        get_video_by_youtube_id_service(
            test_db,
            "youtube123",
            user2.id,
        )


# GET ALL VIDEOS TESTS
def test_get_all_videos_service_returns_videos(test_db):
    user = create_test_user(test_db)

    youtube_video_id1 = "test_youtube_id_1"
    title1 = "Test Video Title 1"

    youtube_video_id2 = "test_youtube_id_2"
    title2 = "Test Video Title 2"

    create_video_service(
        test_db,
        youtube_video_id1,
        title1,
        user.id,
    )

    create_video_service(
        test_db,
        youtube_video_id2,
        title2,
        user.id,
    )

    videos = get_all_videos_service(
        test_db,
        user.id,
    )

    assert len(videos) == 2
    assert any(
        video.youtube_video_id == youtube_video_id1
        for video in videos
    )
    assert any(
        video.youtube_video_id == youtube_video_id2
        for video in videos
    )


def test_get_all_videos_service_returns_empty_list(test_db):
    user = create_test_user(test_db)

    videos = get_all_videos_service(
        test_db,
        user.id,
    )

    assert videos == []


def test_get_all_videos_service_only_returns_current_users_videos(test_db):
    user1 = create_test_user(test_db, "user1@example.com")
    user2 = create_test_user(test_db, "user2@example.com")

    create_video_service(
        test_db,
        "youtube123",
        "User 1 Video",
        user1.id,
    )

    create_video_service(
        test_db,
        "youtube456",
        "User 2 Video",
        user2.id,
    )

    user1_videos = get_all_videos_service(
        test_db,
        user1.id,
    )

    user2_videos = get_all_videos_service(
        test_db,
        user2.id,
    )

    assert len(user1_videos) == 1
    assert user1_videos[0].user_id == user1.id

    assert len(user2_videos) == 1
    assert user2_videos[0].user_id == user2.id


# UPDATE VIDEO TESTS
def test_update_video_service_success(test_db):
    user = create_test_user(test_db)

    created_video = create_video_service(
        test_db,
        "test_youtube_id",
        "Test Video Title",
        user.id,
    )

    update_data = {
        "title": "Updated Video Title",
        "description": "Updated description",
    }

    updated_video = update_video_service(
        test_db,
        created_video.id,
        update_data,
        user.id,
    )

    assert updated_video.id == created_video.id
    assert updated_video.title == update_data["title"]
    assert updated_video.description == update_data["description"]
    assert updated_video.user_id == user.id


def test_update_video_service_not_found(test_db):
    user = create_test_user(test_db)

    update_data = {
        "title": "Updated Video Title",
        "description": "Updated description",
    }

    with pytest.raises(VideoNotFoundException):
        update_video_service(
            test_db,
            999,
            update_data,
            user.id,
        )


def test_user_cannot_update_another_users_video(test_db):
    user1 = create_test_user(test_db, "user1@example.com")
    user2 = create_test_user(test_db, "user2@example.com")

    video = create_video_service(
        test_db,
        "youtube123",
        "User 1 Video",
        user1.id,
    )

    with pytest.raises(VideoNotFoundException):
        update_video_service(
            test_db,
            video.id,
            {"title": "Unauthorized Update"},
            user2.id,
        )

    test_db.refresh(video)

    assert video.title == "User 1 Video"


# DELETE VIDEO TESTS
def test_delete_video_service_success(test_db, monkeypatch):
    user = create_test_user(test_db)

    created_video = create_video_service(
        test_db,
        "test_youtube_id",
        "Test Video Title",
        user.id,
    )

    mock_vector_repo = mock_vector_repository(monkeypatch)

    delete_video_service(
        test_db,
        created_video.id,
        user.id,
    )

    mock_vector_repo.delete_chunks_by_video_id.assert_called_once_with(
        video_id=created_video.id,
        user_id=user.id,
    )

    deleted_video = (
        test_db.query(Video)
        .filter(Video.id == created_video.id)
        .first()
    )

    assert deleted_video is None


def test_delete_video_service_not_found(test_db):
    user = create_test_user(test_db)

    with pytest.raises(VideoNotFoundException):
        delete_video_service(
            test_db,
            999,
            user.id,
        )


def test_user_cannot_delete_another_users_video(test_db, monkeypatch):
    user1 = create_test_user(test_db, "user1@example.com")
    user2 = create_test_user(test_db, "user2@example.com")

    video = create_video_service(
        test_db,
        "youtube123",
        "User 1 Video",
        user1.id,
    )

    mock_vector_repo = mock_vector_repository(monkeypatch)

    with pytest.raises(VideoNotFoundException):
        delete_video_service(
            test_db,
            video.id,
            user2.id,
        )

    mock_vector_repo.delete_chunks_by_video_id.assert_not_called()

    assert (
        test_db.query(Video)
        .filter(Video.id == video.id)
        .first()
        is not None
    )
