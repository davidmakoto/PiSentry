"""Shared fixtures. Component-specific fixtures belong in the test module."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from pisentry.config import Config
from pisentry.recording.index import Index


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """A fully synthetic config rooted in a temp dir, safe for any test."""
    return Config.model_validate(
        {
            "camera": {
                "backend": "synthetic",
                "main_size": [640, 480],
                "lores_size": [320, 240],
                "fps": 10,
                "bitrate": 500_000,
                "keyframe_interval_seconds": 1.0,
            },
            "recording": {
                "directory": str(tmp_path / "recordings"),
                "thumbnail_directory": str(tmp_path / "thumbnails"),
                "segment_seconds": 10,
            },
            "retention": {"check_interval_seconds": 10},
            "database_path": str(tmp_path / "pisentry.db"),
            "log_level": "DEBUG",
        }
    )


@pytest.fixture
def index(config: Config) -> Iterator[Index]:
    config.ensure_directories()
    ix = Index(config.database_path)
    yield ix
    ix.close()


@pytest.fixture(scope="session")
def ffmpeg_path() -> str:
    """Skip a test module cleanly on a machine without ffmpeg."""
    path = shutil.which("ffmpeg")
    if path is None:
        pytest.skip("ffmpeg is not installed")
    return path
