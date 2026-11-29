



import argparse
import logging

from app.db.models import VideoStatus
from app.db.session import SessionLocal
from app.ingestion.pipeline import VideoIngestionPipeline
from app.services.video_service import (
    create_video_service,
    update_video_service,
)
from app.vectorstore.repository import VectorRepository

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def ingest_video(youtube_video_id: str, title: str) -> None:
    db = SessionLocal()

    try:
        # Step 1: Create or reuse the SQLite video record.
        video = create_video_service(
            db=db,
            youtube_video_id=youtube_video_id,
            title=title,
        )

        video_id = video.id

        logger.info("Video registered. Internal ID: %s", video_id)

        # Step 2: Mark video as processing.
        update_video_service(
            db=db,
            video_id=video_id,
            update_data={"status": VideoStatus.PROCESSING},
        )

        # Step 3: Fetch transcript, preprocess, chunk and store in Qdrant.
        pipeline = VideoIngestionPipeline()

        result = pipeline.ingest_video(
            video_id=video_id,
            youtube_video_id=youtube_video_id,
        )

        # Step 4: Mark ingestion completed.
        update_video_service(
            db=db,
            video_id=video_id,
            update_data={"status": VideoStatus.COMPLETED},
        )

        # Step 5: Verify Qdrant storage.
        repository = VectorRepository()
        stored_chunks = repository.count_chunks_by_video_id(video_id)

        print("\n========== INGESTION SUCCESS ==========")
        print(f"Internal Video ID : {video_id}")
        print(f"YouTube Video ID  : {youtube_video_id}")
        print(f"Generated Chunks  : {result['total_chunks']}")
        print(f"Stored in Qdrant  : {stored_chunks}")
        print(f"Status            : COMPLETED")
        print("=======================================\n")

    except Exception:
        logger.exception("Video ingestion failed.")

        # Mark the record as failed if it was created.
        try:
            if "video_id" in locals():
                update_video_service(
                    db=db,
                    video_id=video_id,
                    update_data={"status": VideoStatus.FAILED},
                )
        except Exception:
            logger.exception("Could not update video status.")

        raise

    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(
        description="Ingest a YouTube video into the RAG system."
    )

    parser.add_argument(
        "--youtube-video-id",
        required=True,
        help="11-character YouTube video ID",
    )

    parser.add_argument(
        "--title",
        default=None,
        help="Optional video title",
    )

    args = parser.parse_args()

    title = args.title or f"YouTube video {args.youtube_video_id}"

    ingest_video(
        youtube_video_id=args.youtube_video_id,
        title=title,
    )


if __name__ == "__main__":
    main()
