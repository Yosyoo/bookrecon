"""The public PDF requires complete, current evidence for the requested range."""

import io
import json
from copy import deepcopy

import numpy as np
import pytest

from bookrecon import vlm_client
from bookrecon.config import VLMConfig
from bookrecon.quality import DIMENSIONS, delivery_verdict
from bookrecon.verification.page_dimensions import build_page_verification_dimensions


def _reports():
    rows = []
    for offset, page in enumerate([2, 7], 1):
        dims = {k: {"status": "pass"} for k in DIMENSIONS}
        dims.update(overall_passed=True, page_number=page)
        rows.append(
            {
                "page_number": page,
                "output_page_start": offset,
                "page_count": 1,
                "compiled": True,
                "visual_verified": True,
                "verification_dimensions": dims,
            }
        )
    checks = {str(t["page_number"]): deepcopy(t["verification_dimensions"]) for t in rows}
    return {"pages": 2, "page_telemetry": rows}, {"page_dimensions": checks, "overall_passed": True}


@pytest.mark.parametrize(
    "defect", ["none", "swap", "duplicate", "gap", "absent", "spill", "mismatch", "incomplete"]
)
def test_assembled_gate(defect):
    report, verification = _reports()
    row = report["page_telemetry"][1]
    if defect == "swap":
        report["page_telemetry"].reverse()
    if defect == "duplicate":
        row["page_number"] = 2
    if defect == "gap":
        row["output_page_start"] = 3
    if defect == "absent":
        verification = {}
    if defect == "mismatch":
        verification["page_dimensions"]["7"]["content"]["status"] = "fail"
    if defect == "incomplete":
        verification.pop("overall_passed")
    q = delivery_verdict(report, verification, [2, 7], 3 if defect == "spill" else 2)
    assert q["pdf_generated"]
    assert q["accepted"] == q["verification_passed"] == (defect == "none")


@pytest.mark.parametrize("key", DIMENSIONS)
def test_false_overall_pass_never_masks_unknown(key):
    report, verification = _reports()
    for dims in (
        report["page_telemetry"][0]["verification_dimensions"],
        verification["page_dimensions"]["2"],
    ):
        dims[key]["unknown"] = ["insufficient evidence"]
    q = delivery_verdict(report, verification, [2, 7], 2)
    assert q["verification_complete"] and not q["verification_passed"] and not q["accepted"]


def test_unknown_geometry_and_unbound_visual_are_not_success():
    tel = {
        "page_number": 1,
        "compiled": True,
        "visual_verified": True,
        "layout": {"char_pos": {"measured_char_ratio": 0.1, "match_coverage": 1}},
    }
    dims = build_page_verification_dimensions(tel)
    assert dims.geometry.status == dims.visual.status == "unknown"
    assert not dims.overall_passed


def test_truncated_prose_does_not_become_a_candidate(monkeypatch, tmp_path):
    cfg = VLMConfig(base_url="https://example.test", model="synthetic")
    marker = "synthetic-private-value"
    monkeypatch.setenv(cfg.api_key_env, marker)
    response = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {
                    "content": "@@paragraph\nfirst" + "　" * 300,
                    "reasoning_content": marker,
                },
            }
        ],
        "usage": {"total_tokens": 23, "extra": marker},
    }
    monkeypatch.setattr(
        vlm_client, "urlopen", lambda *a, **kw: io.BytesIO(json.dumps(response).encode())
    )
    with vlm_client.record_model_calls(tmp_path / "private") as calls:
        assert vlm_client.call_mllm_vision("test", [np.zeros((10, 10), np.uint8)], cfg) is None
    status = calls[0]["status"]
    assert status["outcome"] == "truncated" and status["usage"] == {"total_tokens": 23}
    paths = list((tmp_path / "private").glob("*.json"))
    assert len(paths) == 2
    for path in paths:
        assert not path.stat().st_mode & 0o077
        assert marker not in path.read_text() and "Authorization" not in path.read_text()


def test_missing_dimension_is_incomplete_even_when_both_reports_match():
    report, verification = _reports()
    for dims in (
        report["page_telemetry"][0]["verification_dimensions"],
        verification["page_dimensions"]["2"],
    ):
        dims.pop("typography")
    q = delivery_verdict(report, verification, [2, 7], 2)
    assert not q["verification_complete"] and not q["accepted"]


def test_archive_failure_does_not_retry_paid_inference(monkeypatch, tmp_path):
    cfg = VLMConfig(base_url="https://example.test", model="synthetic")
    monkeypatch.setenv(cfg.api_key_env, "synthetic")
    invoked = []

    def request(*args, **kwargs):
        invoked.append(True)
        return io.BytesIO(b'{"choices":[{"message":{"content":"response"}}]}')

    def save(path, *_):
        if path.name.endswith(".response.json"):
            raise OSError("disk full")

    monkeypatch.setattr(vlm_client, "urlopen", request)
    monkeypatch.setattr(vlm_client, "_save_private", save)
    with vlm_client.record_model_calls(tmp_path), pytest.raises(OSError, match="disk full"):
        vlm_client.call_mllm_vision("test", [], cfg)
    assert len(invoked) == 1


def test_keepalive_does_not_refresh_model_budget(monkeypatch):
    cfg = VLMConfig(base_url="https://example.test", model="synthetic", timeout=10)
    monkeypatch.setenv(cfg.api_key_env, "synthetic")
    now = [0]

    class SlowResponse(io.BytesIO):
        def read1(self, size):
            now[0] += 6
            return b" " if now[0] < 20 else b""

    monkeypatch.setattr(vlm_client.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(vlm_client, "urlopen", lambda *a, **kw: SlowResponse())
    status = {}
    assert vlm_client.call_mllm_vision("test", [], cfg, diagnostics=status) is None
    assert status == {"outcome": "timeout", "attempts": 1} and now[0] == 12
