


import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import Video, IngestionJob, IngestionJobStatus
from app.db.repositories.job_repository import (
    create_job,
    get_job_by_id,
    get_jobs_by_video_id,
    update_job,
    delete_job,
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


def create_test_video(db):
    video = Video(
        youtube_video_id="test_video_123",
        title="Test Video",
    )
    db.add(video)
    db.commit()
    db.refresh(video)

    return video


def test_create_job(test_db):
    video = create_test_video(test_db)

    job = create_job(
        test_db,
        {"video_id": video.id},
    )

    assert job.id is not None
    assert job.video_id == video.id
    assert job.status == IngestionJobStatus.PENDING
    assert job.retry_count == 0


def test_get_job_by_id(test_db):
    video = create_test_video(test_db)
    job = create_job(test_db, {"video_id": video.id})

    result = get_job_by_id(test_db, job.id)

    assert result is not None
    assert result.id == job.id
    assert result.video_id == video.id


def test_get_job_by_id_not_found(test_db):
    result = get_job_by_id(test_db, 999)

    assert result is None


def test_get_jobs_by_video_id(test_db):
    video = create_test_video(test_db)

    create_job(test_db, {"video_id": video.id})
    create_job(test_db, {"video_id": video.id})

    jobs = get_jobs_by_video_id(test_db, video.id)

    assert len(jobs) == 2
    assert all(job.video_id == video.id for job in jobs)


def test_get_jobs_by_video_id_empty(test_db):
    video = create_test_video(test_db)

    jobs = get_jobs_by_video_id(test_db, video.id)

    assert jobs == []


def test_get_jobs_by_video_id_latest_first(test_db):
    video = create_test_video(test_db)

    first = create_job(test_db, {"video_id": video.id})
    second = create_job(test_db, {"video_id": video.id})

    jobs = get_jobs_by_video_id(test_db, video.id)

    assert jobs[0].id == second.id
    assert jobs[1].id == first.id


def test_update_job(test_db):
    video = create_test_video(test_db)
    job = create_job(test_db, {"video_id": video.id})

    updated_job = update_job(
        test_db,
        job.id,
        {
            "status": IngestionJobStatus.FAILED,
            "retry_count": 1,
            "error_message": "Transcript fetch failed",
        },
    )

    assert updated_job is not None
    assert updated_job.status == IngestionJobStatus.FAILED
    assert updated_job.retry_count == 1
    assert updated_job.error_message == "Transcript fetch failed"

    # Verify changes persisted in database
    saved_job = get_job_by_id(test_db, job.id)

    assert saved_job.status == IngestionJobStatus.FAILED
    assert saved_job.retry_count == 1


def test_update_job_not_found(test_db):
    result = update_job(
        test_db,
        999,
        {"retry_count": 1},
    )

    assert result is None


def test_update_job_invalid_field(test_db):
    video = create_test_video(test_db)
    job = create_job(test_db, {"video_id": video.id})

    with pytest.raises(ValueError, match="Invalid update field: video_id"):
        update_job(
            test_db,
            job.id,
            {"video_id": 999},
        )


def test_delete_job(test_db):
    video = create_test_video(test_db)
    job = create_job(test_db, {"video_id": video.id})

    result = delete_job(test_db, job.id)

    assert result is True
    assert get_job_by_id(test_db, job.id) is None


def test_delete_job_not_found(test_db):
    result = delete_job(test_db, 999)

    assert result is False
