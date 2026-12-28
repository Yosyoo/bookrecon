"""Shared pytest fixtures for BookRecon."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_local_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent unit tests from reading a developer's real `.env` file in the workspace."""
    monkeypatch.setenv("BOOKRECON_ENV_FILE", "")
