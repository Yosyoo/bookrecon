"""Calibration isolation. Synthetic transport replies only test the audit contract."""

import io
import json

import pytest
import typst

from bookrecon import heldout, vlm_client
from bookrecon.config import VLMConfig
from bookrecon.discovery.clustering import discover_book_page_types
from bookrecon.glyphs import atlas
from bookrecon.harness.theme_cache import theme_directory
from bookrecon.program import DegradationParams
from bookrecon.spec import book_census
from bookrecon.util import write_json


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "sample.pdf"
    path.write_bytes(typst.compile(b'#set page(width: 160pt,height: 240pt,margin: 15pt)\n' +
                                   b'#pagebreak()\n'.join([b'Body text\n'] * 8)))
    return path


def test_background_sampling_excludes_before_render(pdf, tmp_path, monkeypatch):
    monkeypatch.setattr(book_census, "_analyze_single_page_profile",
                        lambda g, p, **kw: book_census.PageArchetypeProfile(page_number=p, ink_ratio=0.1))
    withheld = [1, 3, 5]
    kept = [2, 4, 6, 7, 8]
    c = book_census.scan_whole_book_census(pdf, excluded=withheld)
    assert c.sampled_pages == kept and c.excluded_pages == withheld
    assert set(c.exemplar_pages).issubset(kept)
    with pytest.raises(ValueError, match="No pages"):
        book_census.scan_whole_book_census(pdf, excluded=range(1, 9))
    discovery = discover_book_page_types(pdf, excluded=withheld)
    assert [f.page_number for f in discovery.features] == kept
    monkeypatch.setattr(atlas, "_get_rapidocr_engine", lambda: lambda *a, **kw: None)
    result = atlas.build_glyph_atlas(pdf, 18, DegradationParams(), tmp_path / "atlas",
                                     excluded=withheld, max_pages=3)
    assert result.sampled_pages == kept[:3]


def test_census_secondary_probes_respect_exclusions(tmp_path, monkeypatch):
    pdf = tmp_path / "long.pdf"
    pdf.write_bytes(typst.compile(b'#set page(width: 60pt,height: 80pt,margin: 4pt)\n' +
                                  b'#pagebreak()\n'.join([b'x\n'] * 80)))
    inspected = []

    def profile(gray, pnum, **kwargs):
        inspected.append(pnum)
        return book_census.PageArchetypeProfile(page_number=pnum)

    monkeypatch.setattr(book_census, "_analyze_single_page_profile", profile)
    c = book_census.scan_whole_book_census(pdf, max_sample_pages=4, excluded=[4, 5, 72])
    assert len(inspected) > 4
    assert not set(inspected).intersection([4, 5, 72])
    assert c.sampled_pages == sorted(inspected)


def test_theme_exclusion_scope(tmp_path):
    def scope(excluded):
        return theme_directory(tmp_path, "hash", "model", True, excluded=excluded)
    assert scope([3, 2, 3]) == scope([2, 3])
    assert scope([3]) != scope([2, 3]) != scope([])


def test_split_and_probe_fail_closed(pdf, tmp_path, monkeypatch):
    output = tmp_path / "trial"
    cfg = VLMConfig()
    with pytest.raises(ValueError, match="disjoint"):
        heldout.run_heldout(pdf, output, "1-3", "3-5", 2, cfg)
    assert not output.exists()
    monkeypatch.setattr(heldout, "run_v2_book_pipeline", lambda *a, **k: pytest.fail("unexpected model run"))
    trial = heldout.run_heldout(pdf, output, "1,2", "3", 2, cfg)
    assert trial["status"] == "vision_unverified" and not trial["phases"]
    with pytest.raises(FileExistsError):
        heldout.run_heldout(pdf, output, "1,2", "3", 2, cfg)


@pytest.mark.parametrize("defect", ["none", "leak", "theme", "diagnostic", "no_reply"])
def test_heldout_orchestration(pdf, tmp_path, monkeypatch, defect):
    output = tmp_path / "trial"
    monkeypatch.setenv("BOOKRECON_VLM_API_KEY", "synthetic")
    cfg = VLMConfig(base_url="https://example.test", model="synthetic")
    monkeypatch.setattr(heldout, "vision_probe", lambda _: {"vision_verified": True})
    monkeypatch.setattr(vlm_client, "urlopen", lambda *a, **k: io.BytesIO(
        b'{"choices":[{"message":{"content":"test"}}]}'))
    phases = []

    def simulate(source, folder, **kw):
        import numpy as np
        pages = kw["decode_pages"]
        phases.append(pages)
        target = pages == [4, 6]
        assert kw["measure_excluded"] == [4, 6] and kw["engine"] == "hierarchy"
        assert kw["frozen_manifest"] == ("version" if target else None)
        if defect != "no_reply":
            vlm_client.call_mllm_vision("test", [np.ones((20, 20), dtype=np.uint8)], cfg)
        write_json(folder / "measurement_scope.json", {"excluded": [4, 6], "sampled": {"glyph_atlas": [1]}})
        write_json(folder / "whole_book_census.json",
                   {"excluded_pages": [4, 6], "sampled_pages": [1, 2], "exemplar_pages": [1]})
        write_json(folder / "discovery.json", {"features": [{"page_number": 4 if defect == "leak" else 2}]})
        write_json(folder / "quality.json", {"state": "review"})
        (folder / "book_theme.typ").write_text("changed" if target and defect == "theme" else "same")
        write_json(folder / "hierarchy_typst/hierarchy_report.json", {
            "spec_cache_hit": target, "theme_manifest_sha256": None if defect == "diagnostic" else "version",
            "page_telemetry": [{"page_number": n} for n in pages],
        })

    monkeypatch.setattr(heldout, "run_v2_book_pipeline", simulate)
    if defect in ("leak", "theme"):
        with pytest.raises(ValueError, match="leakage|frozen theme"):
            heldout.run_heldout(pdf, output, "1,2", "4,6", 2, cfg)
    else:
        heldout.run_heldout(pdf, output, "1,2", "4,6", 2, cfg)
    result = json.loads((output / "heldout.json").read_text())
    assert result["status"] == {"none": "completed", "diagnostic": "calibration_not_frozen",
                                "no_reply": "no_image_response"}.get(defect, "failed")
    assert phases == ([[1, 2], [4, 6]] if defect in ("theme", "none") else [[1, 2]])
    assert "synthetic" not in str(result["phases"])
