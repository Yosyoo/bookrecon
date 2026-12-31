from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pytest

from bookrecon.ir.experimental_grid import coalesce, partition, validate_plan, walk
from bookrecon.nontext.svg_candidate import parse_svg, refine_circles, registration, translated


@pytest.mark.parametrize(
    "body",
    [
        '<image href="x"/>',
        "<script/>",
        '<rect onclick="x"/>',
        '<path fill="url(//x)"/>',
        '<defs><marker id="a"><path marker-end="url(#a)"/></marker></defs>',
        '<g id="a"/><path id="a"/>',
        '<path fill="url(#missing)"/>',
        '<style>@import "x";</style>',
        '<style>.c{fill:url(//a)}</style><rect class="c"/>',
        "<foreignObject/>",
        '<path style="filter:blur(1px)"/>',
    ],
)
def test_reject_external_active_or_recursive_svg(body):
    with pytest.raises(ValueError):
        parse_svg(f'<svg viewBox="0 0 10 20">{body}</svg>')


def test_svg_subset_and_namespace_tracking():
    raw = """<svg xmlns="urn:example" width="20" height="10">
    <style type="text/css">.a{stroke:black}.b{fill:red}</style>
    <rect class="b a" style="fill:white"/></svg>"""
    with pytest.raises(ValueError):
        parse_svg(raw)
    log = []
    root = parse_svg(raw, log)
    assert log and root[0].attrib == {"fill": "white", "stroke": "black"}
    assert parse_svg(ET.tostring(root, encoding="unicode")).get("viewBox") == "0 0 20.0 10.0"
    with pytest.raises(ValueError):
        parse_svg("<!DOCTYPE svg><svg/>")
    with pytest.raises(ValueError):
        parse_svg('<svg viewBox="0 0 nan 1"/>')
    with pytest.raises(ET.ParseError):
        parse_svg("<svg>")


@pytest.mark.parametrize("dx,dy", [(3, -4), (-2, 3), (0, 0)])
def test_registration_sign_and_scale(dx, dy):
    gray = np.full((100, 160), 255, np.uint8)
    gray[20:45, 67:91] = 0
    assert registration(gray, np.roll(gray, (-dy, -dx), (0, 1))) == (dx, dy)
    root = parse_svg('<svg viewBox="0 0 80 50"><defs/><path d="M0 2L1 2"/></svg>')
    translated(root, dx, dy, 160, 100)
    assert len(root) == 2 and root[0].tag == "defs"
    if dx or dy:
        assert root[1].get("transform") == f"translate({dx / 2} {dy / 2})"


@pytest.mark.parametrize("shift", [-3, 2])
def test_local_ring_fit_requires_evidence(shift):
    gray = np.full((200, 200), 255, np.uint8)
    root = parse_svg('<svg viewBox="0 0 200 200"><circle cx="100" cy="100" r="50"/></svg>')
    assert not refine_circles(root, gray)
    cv2.circle(gray, (100 + shift, 101), 52, 0, 2, cv2.LINE_AA)
    assert refine_circles(root, gray)[0]["to"] == pytest.approx([100 + shift, 101, 52], abs=0.3)


def test_compound_stream_geometry_and_conservation():
    boxes = {
        "a": [10, 10, 50, 60],
        "b": [10, 65, 50, 95],
        "c": [55, 51, 95, 95],
        "I": [55, 10, 95, 46],
    }
    regions, chains = coalesce(boxes, [["a", "b", "c"]], 12)
    assert chains == [["a", "c"]] and len(boxes) == 4
    stream = {"name": "s", "role": "body", "frames": chains[0], "paragraphs": [[2, 1], [3]]}
    plan = {"streams": [stream], "tree": partition(regions, [0, 0, 100, 100], 2)}

    def check():
        return validate_plan(plan, True, 3, {"I": [55, 10, 40, 36]}, (100, 100))

    assert check()["a"] == pytest.approx((44, 89))
    stream["paragraphs"] = [[1, 1, 3]]
    with pytest.raises(ValueError):
        check()


def test_never_fuse_across_object_or_silently_drop_overlap():
    boxes = {"a": [0, 0, 40, 40], "b": [0, 45, 40, 80], "I": [2, 41, 10, 44]}
    assert coalesce(boxes, [["a", "b"]], 12)[0] == boxes
    with pytest.raises(ValueError):
        partition({"a": [0, 0, 50, 40], "b": [5, 20, 30, 50]}, [0, 0, 60, 60], 2)
    with pytest.raises(ValueError):
        list(walk(["x", [1, float("nan")], ["a", "b"]], 100, 100))


def test_source_ids_include_only_identified_graphic_lettering():
    plan = {
        "embedded": {"I": [2]},
        "tree": ["x", [1, 1], ["a", "I"]],
        "streams": [{"name": "s", "frames": ["a"], "role": "body", "paragraphs": [[1]]}],
    }
    assert validate_plan(plan, True, 2, {"I": [0, 0, 10, 10]}, (60, 60))
    plan["embedded"]["I"] = [1]
    with pytest.raises(ValueError):
        validate_plan(plan, True, 2, {"I": [0, 0, 10, 10]}, (60, 60))


def test_orphan_rows_and_measured_typst_pitch(tmp_path, monkeypatch):
    import json
    from io import BytesIO
    from pathlib import Path

    import pdfplumber
    import typst

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.audits.a93.region import boxes
    from scripts.audits.a93.render import compile_source

    rows = [[10, 10, 20, 20, "A", 1], [10, 30, 20, 40, "B", 1], [10, 50, 20, 60, "C", 1]]
    for name, data in {
        "ocr": {"size": [150, 120], "rows": rows},
        "assets": {},
        "theme": {"font": "Libertinus Serif", "pt": 12, "tracking": 0, "pitch": 19},
        "regions": [{"label": "text", "bbox_px": [25, 25, 50, 50]}],
    }.items():
        (tmp_path / (name + ".json")).write_text(json.dumps(data))
    assert [b[2] for b in boxes(tmp_path)] == ["text", "unassigned", "unassigned"]
    for note, pitch in [(None, 19), ([9, 13], 13)]:
        plan = {
            "tree": "a",
            "note": note,
            "streams": [
                {"name": "s", "frames": ["a"], "role": "note", "paragraphs": [[1], [2], [3]]}
            ],
        }
        blob = typst.compile(compile_source(tmp_path, plan, True).encode())
        with pdfplumber.open(BytesIO(blob)) as doc:
            assert len(doc.pages) == 1
            a, b, c = doc.pages[0].chars
            assert b["top"] - a["top"] == pytest.approx(pitch, abs=0.01)
            assert c["top"] - b["top"] == pytest.approx(pitch, abs=0.01)


def test_spill_repair_cannot_choose_by_target_score(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.audits.a93.check_flow import first_fit

    for name, pages, score in (("H", 2, 50), ("Hwide", 1, 5), ("Hfull", 1, 200)):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "report.json").write_text(json.dumps({"pages": pages, "within_5pt": score}))
    assert first_fit(tmp_path).name == "Hwide"
    (tmp_path / "H/report.json").write_text(json.dumps({"error": "invalid order"}))
    assert first_fit(tmp_path) is None
