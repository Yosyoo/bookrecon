"""Unit tests for LocalVL model validation and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from bookrecon.local_vl import LocalVL


def test_local_vl_rejects_missing_weights(tmp_path: Path):
    with pytest.raises(ValueError, match="model.safetensors"):
        LocalVL(tmp_path / "missing-model", tmp_path / "cache")
