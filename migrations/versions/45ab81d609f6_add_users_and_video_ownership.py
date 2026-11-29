
"""add users and video ownership

Revision ID: 45ab81d609f6
Revises: 23dbf9f04019
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "45ab81d609f6"
down_revision: Union[str, Sequence[str], None] = "23dbf9f04019"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None



def upgrade() -> None:
    # Create users table
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("hashed_password", sa.String(length=255), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_index("ix_users_email", "users", ["email"], unique=True)
    op.create_index("ix_users_id", "users", ["id"], unique=False)

    dialect = op.get_bind().dialect.name

    if dialect == "sqlite":
        with op.batch_alter_table(
            "videos",
            recreate="always",
        ) as batch_op:
            batch_op.add_column(
                sa.Column("user_id", sa.Integer(), nullable=True)
            )
            batch_op.drop_index("ix_videos_youtube_video_id")
            batch_op.create_index(
                "ix_videos_youtube_video_id",
                ["youtube_video_id"],
                unique=False,
            )
            batch_op.create_index(
                "ix_videos_user_id",
                ["user_id"],
                unique=False,
            )
            batch_op.create_unique_constraint(
                "uq_video_user_youtube_id",
                ["user_id", "youtube_video_id"],
            )
            batch_op.create_foreign_key(
                "fk_videos_user_id_users",
                "users",
                ["user_id"],
                ["id"],
            )

    else:
        op.add_column(
            "videos",
            sa.Column("user_id", sa.Integer(), nullable=True),
        )

        op.drop_index(
            "ix_videos_youtube_video_id",
            table_name="videos",
        )

        op.create_index(
            "ix_videos_youtube_video_id",
            "videos",
            ["youtube_video_id"],
            unique=False,
        )

        op.create_index(
            "ix_videos_user_id",
            "videos",
            ["user_id"],
            unique=False,
        )

        op.create_unique_constraint(
            "uq_video_user_youtube_id",
            "videos",
            ["user_id", "youtube_video_id"],
        )

        op.create_foreign_key(
            "fk_videos_user_id_users",
            "videos",
            "users",
            ["user_id"],
            ["id"],
        )
    # Prevent duplicate YouTube videos for records without an owner.
    op.create_index(
        "uq_videos_unowned_youtube_video_id",
        "videos",
        ["youtube_video_id"],
        unique=True,
        sqlite_where=sa.text("user_id IS NULL"),
        postgresql_where=sa.text("user_id IS NULL"),
    )


def downgrade() -> None:

    op.drop_index(
        "uq_videos_unowned_youtube_video_id",
        table_name="videos",
    )
    dialect = op.get_bind().dialect.name

    if dialect == "sqlite":
        with op.batch_alter_table(
            "videos",
            recreate="always",
        ) as batch_op:
            batch_op.drop_constraint(
                "fk_videos_user_id_users",
                type_="foreignkey",
            )
            batch_op.drop_constraint(
                "uq_video_user_youtube_id",
                type_="unique",
            )
            batch_op.drop_index("ix_videos_user_id")
            batch_op.drop_index("ix_videos_youtube_video_id")
            batch_op.create_index(
                "ix_videos_youtube_video_id",
                ["youtube_video_id"],
                unique=True,
            )
            batch_op.drop_column("user_id")

    else:
        op.drop_constraint(
            "fk_videos_user_id_users",
            "videos",
            type_="foreignkey",
        )

        op.drop_constraint(
            "uq_video_user_youtube_id",
            "videos",
            type_="unique",
        )

        op.drop_index("ix_videos_user_id", table_name="videos")
        op.drop_index(
            "ix_videos_youtube_video_id",
            table_name="videos",
        )

        op.create_index(
            "ix_videos_youtube_video_id",
            "videos",
            ["youtube_video_id"],
            unique=True,
        )

        op.drop_column("videos", "user_id")

    op.drop_index("ix_users_id", table_name="users")
    op.drop_index("ix_users_email", table_name="users")
    op.drop_table("users")
