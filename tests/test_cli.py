"""Unit tests for the streamlined BookRecon CLI and configuration validation."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from bookrecon.cli import app
from bookrecon.config import ReconstructionConfig


def test_cli_doctor_reports_local_toolchain():
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert "tools" in data
    assert data["cjk_book_fonts_discovered"] >= 3


def test_vlm_credential_check_uses_env(monkeypatch):
    cfg = ReconstructionConfig.model_validate(
        {
            "vlm": {"base_url": "https://test.invalid", "model": "deepseek-flash"},
            "ocr": {"provider": "paddle", "token_env": "TEST_OCR_KEY"},
        }
    )
    monkeypatch.delenv("BOOKRECON_VLM_API_KEY", raising=False)
    monkeypatch.delenv("TEST_OCR_KEY", raising=False)
    assert cfg.missing_credentials() == ["BOOKRECON_VLM_API_KEY", "TEST_OCR_KEY"]
    assert cfg.missing_credentials(include_ocr=False) == ["BOOKRECON_VLM_API_KEY"]
    monkeypatch.setenv("BOOKRECON_VLM_API_KEY", "test-value")
    monkeypatch.setenv("TEST_OCR_KEY", "test-value")
    assert cfg.missing_credentials() == []


def test_default_ocr_needs_no_provider_token_and_rejects_retired_route():
    config = ReconstructionConfig()
    assert config.ocr.provider == "paddle_local"
    assert config.missing_credentials(include_vlm=False) == []
    with pytest.raises(ValidationError):
        ReconstructionConfig.model_validate({"ocr": {"provider": "hybrid"}})
