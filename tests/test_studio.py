import io

import pytest
from pypdf import PdfWriter

from bookrecon.studio import server


@pytest.fixture
def book(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "BOOKS", tmp_path)
    monkeypatch.setattr(server, "RUNS", tmp_path / "runs")
    pdf = PdfWriter()
    pdf.add_blank_page(width=120, height=180)
    stream = io.BytesIO()
    pdf.write(stream)
    data = stream.getvalue()
    server.import_pdf(io.BytesIO(data), len(data), "demo.pdf")
    return data


def test_studio_import_and_preview(book):
    assert server.library() == [{"name": "demo.pdf", "pages": 1, "size": len(book)}]
    path = server.BOOKS / "demo.pdf"
    assert server.document(path, 1).startswith(b"\xff\xd8")
    with pytest.raises(ValueError):
        server.document(path, 2)
    for name in ("../other.pdf", "demo.pdf", "demo.txt"):
        with pytest.raises(ValueError):
            server.import_pdf(io.BytesIO(book), len(book), name)
    assert path.read_bytes() == book


def test_studio_cli_arguments(book):
    job = {"name": "demo.pdf", "mode": "hierarchy", "first": 1, "last": 1, "dpi": 144, "rounds": 3}
    args = server.command(job, server.RUNS, True)
    assert args[args.index("--engine") + 1] == "hierarchy"
    assert "--spec-cache" in args
    with pytest.raises(ValueError):
        server.command(job, server.RUNS, False)
    for change in (
        {"name": "../demo.pdf"},
        {"mode": "facsimile"},
        {"rounds": 1},
        {"first": 0},
        {"last": 2},
        {"dpi": 0},
        {"mode": "other"},
    ):
        with pytest.raises(ValueError):
            server.command(job | change, server.RUNS, True)
    assert "--config" in server.command(job | {"mode": "hierarchy"}, server.RUNS, True)
    assert "--pages" not in server.command(job | {"mode": "census"}, server.RUNS, False)


def test_studio_history(book):
    folder = server.RUNS / "sample"
    folder.mkdir(parents=True)
    jobs = server.Jobs()
    jobs.save({"id": "sample", "state": "running"})
    assert server.Jobs().snapshot()[0]["state"] == "interrupted"
    jobs.save({"id": "sample", "state": "done"})
    (folder / "book.pdf").write_bytes(book)
    (folder / "other.pdf").write_bytes(book)
    assert list(server.Jobs().snapshot()[0]["files"]) == ["book.pdf"]


def test_model_settings_preserve_original_credentials_without_exposing_them(tmp_path, monkeypatch):
    from bookrecon.studio.settings import ModelSettings, original_config, settings_info

    original = original_config().vlm
    monkeypatch.delenv("BOOKRECON_VLM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("BOOKRECON_VLM_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.setenv(original.api_key_env, "synthetic-workbench-test")
    settings = ModelSettings.from_environment()
    info = settings_info(settings)
    assert info["original"] == {"base_url": original.base_url, "model": original.model}
    assert info["active"]["key_source"] == "environment"
    assert settings.api_key not in str(info)
    same = settings.update(info["original"] | {"api_key": ""})
    assert same.ready
    other = settings.update(
        {"base_url": "https://example.test/v1", "model": "vision", "api_key": ""}
    )
    assert not other.ready
    env = {}
    path = same.prepare_job(tmp_path, env)
    assert env[original.api_key_env] == settings.api_key
    assert settings.api_key not in path.read_text()
    assert settings.api_key not in repr(settings)


def test_model_settings_persist_to_env_file_and_reload(tmp_path, monkeypatch):
    from bookrecon.studio.settings import ModelSettings

    env_path = tmp_path / ".env"
    monkeypatch.setenv("BOOKRECON_ENV_FILE", str(env_path))
    monkeypatch.delenv("BOOKRECON_VLM_API_KEY", raising=False)
    monkeypatch.delenv("BOOKRECON_VLM_BASE_URL", raising=False)
    monkeypatch.delenv("BOOKRECON_VLM_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    initial = ModelSettings.from_environment()
    assert not initial.ready

    updated = initial.update(
        {
            "base_url": "https://api.example.test/v1",
            "model": "vision-pro",
            "api_key": "synthetic-saved-key",
        }
    ).save()
    assert updated.ready
    assert updated.source == "file"
    assert (env_path.stat().st_mode & 0o777) == 0o600

    reloaded = ModelSettings.from_environment()
    assert reloaded.ready
    assert reloaded.source == "file"
    assert reloaded.base_url == "https://api.example.test/v1"
    assert reloaded.model == "vision-pro"
    assert reloaded.api_key == "synthetic-saved-key"

    # Switching origin without a new key clears the persisted key instead of leaking it.
    switched = reloaded.update(
        {
            "base_url": "https://other.example.test/v1",
            "model": "other-vision",
            "api_key": "",
        }
    ).save()
    assert not switched.ready
    reloaded_after = ModelSettings.from_environment()
    assert not reloaded_after.ready
    assert reloaded_after.base_url == "https://other.example.test/v1"
    assert "synthetic-saved-key" not in env_path.read_text(encoding="utf-8")


def test_model_connection_is_a_list_request(monkeypatch):
    from contextlib import contextmanager

    import httpx

    from bookrecon.studio.settings import ModelSettings

    @contextmanager
    def stream(method, url, *, headers, timeout):
        assert method == "GET"
        assert url == "https://example.test/v1/models"
        assert headers["Authorization"] == "Bearer synthetic-workbench-test"
        assert timeout == 10
        yield httpx.Response(200)

    monkeypatch.setattr(httpx, "stream", stream)
    settings = ModelSettings("https://example.test/v1/chat/completions", "vision")
    with pytest.raises(ValueError, match="API Key"):
        settings.check_connection()
    saved = settings.update(
        {
            "base_url": settings.base_url,
            "model": settings.model,
            "api_key": "synthetic-workbench-test",
        }
    )
    assert "已连接" in saved.check_connection()["message"]


def test_historical_fallback_is_diagnostic_even_when_pdf_exists(book):
    import json

    folder = server.RUNS / "sample"
    report_dir = folder / "hierarchy_typst"
    report_dir.mkdir(parents=True)
    jobs = server.Jobs()
    jobs.save({"id": "sample", "mode": "hierarchy", "state": "done"})
    (folder / "book.pdf").write_bytes(book)
    (report_dir / "hierarchy_report.json").write_text(
        json.dumps(
            {
                "pages": 1,
                "page_telemetry": [
                    {"page_number": 2, "compiled": True, "compiled_via_fallback": True}
                ],
            }
        )
    )
    entry = server.Jobs().snapshot()[0]
    assert entry["state"] == "diagnostic"
    assert entry["files"]["book.pdf"] == "诊断稿 PDF"
    assert "2" in entry["quality"]["diagnostic"]


def test_results_expose_only_page_panels_and_label_baselines(tmp_path):
    folder = tmp_path / "hierarchy_typst"
    folder.mkdir()
    for name in ("compare-p0007.png", "compare-pother.png", "page-1.png"):
        (folder / name).touch()
    (tmp_path / "book.pdf").touch()
    (folder / "compare-p0008.png").symlink_to(tmp_path / "book.pdf")
    job = {"mode": "hierarchy", "state": "review"}
    assert server.result_files(job, tmp_path) == {
        "book.pdf": "待复核 PDF",
        "compare-p0007.png": "第 7 页对照",
    }
    job.update(mode="facsimile", state="done")
    assert server.result_files(job, tmp_path) == {"book.pdf": "历史对照 PDF"}
    job.update(state="running")
    assert server.result_files(job, tmp_path) == {}
