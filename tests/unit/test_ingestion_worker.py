
from types import SimpleNamespace
from unittest.mock import Mock

import app.workers.ingestion_worker as ingestion_worker

from app.db.models import IngestionJobStatus, VideoStatus


def setup_worker_mocks(monkeypatch, job, video):
    db = Mock()

    monkeypatch.setattr(
        ingestion_worker,
        "SessionLocal",
        lambda: db,
    )

    monkeypatch.setattr(
        ingestion_worker.job_repository,
        "get_job_by_id",
        Mock(return_value=job),
    )

    monkeypatch.setattr(
        ingestion_worker.job_repository,
        "update_job",
        Mock(),
    )

    monkeypatch.setattr(
        ingestion_worker.video_repository,
        "get_video_by_id",
        Mock(return_value=video),
    )

    monkeypatch.setattr(
        ingestion_worker.video_repository,
        "update_video",
        Mock(),
    )

    return db


def test_process_ingestion_job_success(monkeypatch):
    job = SimpleNamespace(
        id=1,
        video_id=10,
        status=IngestionJobStatus.PENDING,
        retry_count=0,
    )

    video = SimpleNamespace(
        id=10,
        youtube_video_id="testVideo123",
        user_id=7,
    )

    db = setup_worker_mocks(monkeypatch, job, video)

    result = {
        "status": "completed",
        "total_chunks": 5,
    }

    pipeline = SimpleNamespace(
        ingest_video=Mock(return_value=result)
    )

    monkeypatch.setattr(
        ingestion_worker,
        "VideoIngestionPipeline",
        lambda: pipeline,
    )

    output = ingestion_worker.process_ingestion_job(1)

    assert output == result

    pipeline.ingest_video.assert_called_once_with(
        video_id=10,
        youtube_video_id="testVideo123",
        user_id=7,
    )

    job_updates = [
        call.args[2]["status"]
        for call in ingestion_worker.job_repository.update_job.call_args_list
    ]

    video_updates = [
        call.args[2]["status"]
        for call in ingestion_worker.video_repository.update_video.call_args_list
    ]

    assert job_updates == [
        IngestionJobStatus.PROCESSING,
        IngestionJobStatus.COMPLETED,
    ]

    assert video_updates == [
        VideoStatus.PROCESSING,
        VideoStatus.COMPLETED,
    ]

    db.close.assert_called_once()


def test_process_ingestion_job_unowned_video(monkeypatch):
    job = SimpleNamespace(
        id=1,
        video_id=10,
        status=IngestionJobStatus.PENDING,
        retry_count=0,
    )

    video = SimpleNamespace(
        id=10,
        youtube_video_id="testVideo123",
        user_id=None,
    )

    db = setup_worker_mocks(monkeypatch, job, video)

    pipeline_factory = Mock()

    monkeypatch.setattr(
        ingestion_worker,
        "VideoIngestionPipeline",
        pipeline_factory,
    )

    output = ingestion_worker.process_ingestion_job(1)

    assert output is None

    pipeline_factory.assert_not_called()

    failed_job_update = (
        ingestion_worker.job_repository.update_job.call_args_list[-1]
    )

    assert failed_job_update.args[2]["status"] == IngestionJobStatus.FAILED
    assert failed_job_update.args[2]["retry_count"] == 1
    assert "no assigned owner" in failed_job_update.args[2]["error_message"]

    failed_video_update = (
        ingestion_worker.video_repository.update_video.call_args_list[-1]
    )

    assert failed_video_update.args[2]["status"] == VideoStatus.FAILED

    db.close.assert_called_once()


def test_process_ingestion_job_failure(monkeypatch):
    job = SimpleNamespace(
        id=1,
        video_id=10,
        status=IngestionJobStatus.PENDING,
        retry_count=0,
    )

    video = SimpleNamespace(
        id=10,
        youtube_video_id="testVideo123",
        user_id=7,
    )

    db = setup_worker_mocks(monkeypatch, job, video)

    pipeline = SimpleNamespace(
        ingest_video=Mock(
            side_effect=RuntimeError("Pipeline failed")
        )
    )

    monkeypatch.setattr(
        ingestion_worker,
        "VideoIngestionPipeline",
        lambda: pipeline,
    )

    output = ingestion_worker.process_ingestion_job(1)

    assert output is None

    pipeline.ingest_video.assert_called_once_with(
        video_id=10,
        youtube_video_id="testVideo123",
        user_id=7,
    )

    failed_job_update = (
        ingestion_worker.job_repository.update_job.call_args_list[-1]
    )

    assert failed_job_update.args[2]["status"] == IngestionJobStatus.FAILED
    assert failed_job_update.args[2]["retry_count"] == 1
    assert "Pipeline failed" in failed_job_update.args[2]["error_message"]

    failed_video_update = (
        ingestion_worker.video_repository.update_video.call_args_list[-1]
    )

    assert failed_video_update.args[2]["status"] == VideoStatus.FAILED

    db.close.assert_called_once()


def test_process_ingestion_job_not_found(monkeypatch):
    db = Mock()

    monkeypatch.setattr(
        ingestion_worker,
        "SessionLocal",
        lambda: db,
    )

    monkeypatch.setattr(
        ingestion_worker.job_repository,
        "get_job_by_id",
        Mock(return_value=None),
    )

    output = ingestion_worker.process_ingestion_job(999)

    assert output is None
    db.close.assert_called_once()


def test_process_ingestion_job_already_completed(monkeypatch):
    job = SimpleNamespace(
        id=1,
        video_id=10,
        status=IngestionJobStatus.COMPLETED,
        retry_count=0,
    )

    db = setup_worker_mocks(monkeypatch, job, None)

    output = ingestion_worker.process_ingestion_job(1)

    assert output is None

    ingestion_worker.video_repository.get_video_by_id.assert_not_called()
    ingestion_worker.job_repository.update_job.assert_not_called()

    db.close.assert_called_once()
