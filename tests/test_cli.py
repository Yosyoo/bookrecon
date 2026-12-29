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
        }
    )
    monkeypatch.delenv("BOOKRECON_VLM_API_KEY", raising=False)
    assert cfg.missing_credentials() == ["BOOKRECON_VLM_API_KEY"]
    monkeypatch.setenv("BOOKRECON_VLM_API_KEY", "test-value")
    assert cfg.missing_credentials() == []


@pytest.mark.parametrize("obsolete", [{"renderer_backend": "native"}, {"visual_feedback": False}])
def test_retired_pipeline_settings_are_rejected(obsolete):
    with pytest.raises(ValidationError):
        ReconstructionConfig.model_validate(obsolete)


def test_env_store_persistence_and_precedence(tmp_path, monkeypatch):
    from bookrecon.env_store import read_env_file, update_env_file

    env_path = tmp_path / ".env"
    env_path.write_text(
        "# User comment\nUNRELATED_FLAG=keep-me\nexport BOOKRECON_VLM_MODEL='old-model'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("BOOKRECON_ENV_FILE", str(env_path))
    monkeypatch.delenv("BOOKRECON_VLM_API_KEY", raising=False)
    monkeypatch.delenv("BOOKRECON_VLM_BASE_URL", raising=False)
    monkeypatch.delenv("BOOKRECON_VLM_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    saved = update_env_file(
        {
            "BOOKRECON_VLM_BASE_URL": "https://api.example.test/v1",
            "BOOKRECON_VLM_MODEL": "vision-model",
            "BOOKRECON_VLM_API_KEY": "synthetic-persisted-key",
        }
    )
    assert saved == env_path
    assert (env_path.stat().st_mode & 0o777) == 0o600
    raw = env_path.read_text(encoding="utf-8")
    assert "# User comment" in raw
    assert "UNRELATED_FLAG=keep-me" in raw
    assert read_env_file()["BOOKRECON_VLM_MODEL"] == "vision-model"

    # Config loads persisted values from .env when shell env is absent.
    cfg = ReconstructionConfig.load()
    assert cfg.vlm.base_url == "https://api.example.test/v1"
    assert cfg.vlm.model == "vision-model"
    assert cfg.missing_credentials() == []

    # Explicit shell env overrides persisted .env values.
    monkeypatch.setenv("BOOKRECON_VLM_MODEL", "shell-override-model")
    cfg2 = ReconstructionConfig.load()
    assert cfg2.vlm.model == "shell-override-model"


def test_cli_auth_save_show_and_clear(tmp_path, monkeypatch):
    env_path = tmp_path / ".env"
    monkeypatch.setenv("BOOKRECON_ENV_FILE", str(env_path))
    monkeypatch.delenv("BOOKRECON_VLM_API_KEY", raising=False)
    monkeypatch.delenv("BOOKRECON_VLM_BASE_URL", raising=False)
    monkeypatch.delenv("BOOKRECON_VLM_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    runner = CliRunner()
    secret = "synthetic-cli-auth-secret"
    res = runner.invoke(
        app,
        [
            "auth",
            "--base-url",
            "https://api.example.test/v1",
            "--model",
            "demo-vlm",
            "--api-key",
            secret,
        ],
    )
    assert res.exit_code == 0, res.output
    assert secret not in res.output
    data = json.loads(res.output)
    assert data["saved"] is True
    assert data["api_key_configured"] is True
    assert data["api_key_source"] == "file"
    assert data["base_url"] == "https://api.example.test/v1"
    assert data["model"] == "demo-vlm"

    show_res = runner.invoke(app, ["auth", "--show"])
    assert show_res.exit_code == 0
    assert secret not in show_res.output
    show_data = json.loads(show_res.output)
    assert show_data["api_key_configured"] is True
    assert show_data["api_key_source"] == "file"

    clear_res = runner.invoke(app, ["auth", "--clear"])
    assert clear_res.exit_code == 0
    clear_data = json.loads(clear_res.output)
    assert clear_data["cleared"] is True
    assert clear_data["api_key_configured"] is False
    assert secret not in env_path.read_text(encoding="utf-8")


def test_vision_check_uses_image_and_reports_failure(monkeypatch, tmp_path):
    import socket
    from urllib.error import HTTPError, URLError

    from bookrecon import vlm_client

    monkeypatch.setenv("BOOKRECON_VLM_API_KEY", "synthetic")
    monkeypatch.setenv("BOOKRECON_VLM_MODEL", "vision")
    monkeypatch.setenv("BOOKRECON_VLM_BASE_URL", "https://example.test")
    monkeypatch.setattr("secrets.randbelow", lambda _: 123456)
    monkeypatch.setattr(vlm_client.time, "sleep", lambda _: None)

    def request(req, **kwargs):
        parts = json.loads(req.data)["messages"][0]["content"]
        assert "223456" not in parts[0]["text"]
        assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        raise URLError(socket.gaierror("secret detail"))

    monkeypatch.setattr(vlm_client, "urlopen", request)
    response = CliRunner().invoke(app, ["vision-check"])
    assert response.exit_code == 2 and "secret detail" not in response.output
    assert json.loads(response.output) == {
        "model": "vision", "outcome": "dns_error", "vision_verified": False, "attempts": 3,
    }

    def refused(*args, **kwargs):
        raise HTTPError("example", 401, "secret detail", {}, None)

    monkeypatch.setattr(vlm_client, "urlopen", refused)
    response = CliRunner().invoke(app, ["vision-check"])
    assert response.exit_code == 2 and "secret detail" not in response.output
    assert json.loads(response.output)["attempts"] == 1
    assert json.loads(response.output)["outcome"] == "http_401"

    def reply(*args, **kwargs):
        import io
        return io.BytesIO(b'{"choices":[{"message":{"content":"223456"}}]}')

    monkeypatch.setattr(vlm_client, "urlopen", reply)
    response = CliRunner().invoke(app, ["vision-check"])
    assert response.exit_code == 0 and json.loads(response.output)["vision_verified"]


def test_run_rejects_retired_engine_and_refuses_diagnostic_pdf(tmp_path, monkeypatch):
    from bookrecon import v2_pipeline

    pdf = tmp_path / "source.pdf"
    pdf.touch()
    runner = CliRunner()
    for command in (["v2-run", str(pdf)], ["run", str(pdf), "--engine", "facsimile"]):
        assert runner.invoke(app, command).exit_code == 2
    for name in ("BOOKRECON_VLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    result = runner.invoke(app, ["run", str(pdf)])
    assert result.exit_code == 2 and "bookrecon auth" in result.output
    monkeypatch.setenv("BOOKRECON_VLM_API_KEY", "synthetic")
    monkeypatch.setenv("BOOKRECON_VLM_BASE_URL", "https://example.test")
    monkeypatch.setenv("BOOKRECON_VLM_MODEL", "synthetic")
    monkeypatch.setattr(v2_pipeline, "run_v2_book_pipeline", lambda *a, **kw: {
        "deliverables": {"book_pdf": None}, "diagnostic_pdf": "candidate.pdf",
    })
    result = runner.invoke(app, ["run", str(pdf)])
    assert result.exit_code == 2 and "未通过质量验收" in result.output


@pytest.mark.parametrize("status,accepted,code", [
    ("completed", False, 2), ("completed", True, 0), ("failed", True, 2),
])
def test_heldout_cli_requires_completion_and_acceptance(tmp_path, monkeypatch, status, accepted, code):
    from bookrecon import heldout

    pdf = tmp_path / "source.pdf"
    pdf.touch()
    monkeypatch.setattr(heldout, "run_heldout", lambda *a: {"status": status, "accepted": accepted})
    result = CliRunner().invoke(app, [
        "heldout", str(pdf), "--calibration", "1", "--targets", "2", "--output", str(tmp_path),
    ])
    assert result.exit_code == code


def test_eval_real_pdf_requires_complete_page_pairing(tmp_path):
    import typst

    pdf = tmp_path / "source.pdf"
    single = b"#set page(width: 120pt, height: 180pt)\nAlpha"
    pdf.write_bytes(typst.compile(single))
    output = tmp_path / "audit.json"
    cmd = ["eval", str(pdf), str(pdf), "--pages", "1", "--output", str(output)]
    result = CliRunner().invoke(app, cmd)
    assert result.exit_code == 0, result.exception
    report = json.loads(output.read_text())
    assert report["pages_evaluated"] == 1 and report["total_chars_extracted"] == 5
    assert report["mean_strict_ink_iou_300"] == 1.0
    assert report["image_xobjects"] == 0
    spill = tmp_path / "spill.pdf"
    spill.write_bytes(typst.compile(single + b"\n#pagebreak()\nBeta"))
    cmd[2] = str(spill)
    assert CliRunner().invoke(app, cmd).exit_code == 2
    cmd[4] = "1,3"
    assert CliRunner().invoke(app, cmd).exit_code == 2
