import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from bookrecon import vlm_client
from bookrecon.config import VLMConfig
from bookrecon.harness.prompts import designer_tools
from bookrecon.ir.region_graph import Composition, RegionGraph, vertical_route
from bookrecon.measure.components import components


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_paint_and_graph_perturbations(scale):
    scan = np.full((200 * scale, 160 * scale, 3), 255, np.uint8)
    scan[20 * scale : 180 * scale, 10 * scale : 150 * scale] = (250, 230, 215)
    scan[80 * scale : 81 * scale, 30 * scale : 130 * scale] = 60
    assets = {"I1": [40, 100, 60, 40]}
    paint = components(scan, assets, scale)
    assert paint == {
        "panels": [{"box": [10, 20, 150, 180], "fill": "#d7e6fa"}],
        "rules": [{"box": [30, 80, 130, 81], "fill": "#3c3c3c"}],
    }
    evidence = [
        [1, [15, 25, 100, 39], "text", [[1, "A"]]],
        [2, [50, 110, 67, 130], "text", [[2, "B"]]],
        [3, [10, 45, 90, 65], "text", [[3, "C"]]],
        [4, [40, 144, 100, 156], "text", [[4, "D"]]],
    ]
    design = Composition.model_validate(
        {
            "panels": [1],
            "rules": [1],
            "streams": [
                {"order": [1, 3], "starts": [1], "role": "body"},
                {"order": [2], "starts": [], "role": "embedded", "asset": "I1"},
                {"order": [4], "starts": [], "role": "caption", "asset": "I1"},
            ],
        }
    )
    graph = RegionGraph.bind(design, evidence, assets, paint, {})
    assert {e.kind for e in graph.edges} == {
        "flows_to",
        "contains",
        "excludes",
        "embedded_in",
        "caption_of",
    }
    with pytest.raises(ValueError, match="outside"):
        RegionGraph.bind(design, evidence, {"I1": [0, 0, 20, 20]}, paint, {})
    design.streams[0].order = [1, 1]
    with pytest.raises(ValueError, match="duplicate"):
        RegionGraph.bind(design, evidence, assets, paint, {})


@pytest.mark.parametrize("gap", [3, 12, 30])
def test_optional_route_is_independent_of_id_sort(gap):
    blocks = [
        [4, [0, 0, 40, 20], "text", []],
        [7, [50, 0, 90, 20], "text", []],
        [9, [0, 20 + gap, 15, 50 + gap], "text", []],
        [1, [0, 55 + gap, 40, 80 + gap], "text", []],
    ]
    assert vertical_route(blocks[::-1]) == [4, 9, 1, 7]


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.audits.a10.agent import Studio

    cv2.imwrite(str(tmp_path / "scan.png"), np.full((375, 550, 3), 255, np.uint8))
    for name, val in {
        "theme": {"font": "Libertinus Serif", "pt": 11, "tracking": 0, "pitch": 16},
        "assets": {},
        "ocr": {"size": [220, 150], "rows": [[50, 30, 120, 43, "One small example", 1]]},
        "regions": [{"label": "text", "bbox_px": [125, 75, 300, 107.5]}],
        "note": {},
    }.items():
        (tmp_path / (name + ".json")).write_text(json.dumps(val))
    return Studio(tmp_path)


def test_fit_requires_inspection_and_keeps_text_and_size(studio):
    graph = [{"role": "body", "order": [1], "starts": [1]}]
    with pytest.raises(ValueError, match="measure"):
        studio.compose(streams=graph)
    studio.measure([])
    initial = studio.compose(streams=graph)
    assert initial["pages"] == 2 and initial["spill_chars"] > 0
    studio.inspect()
    assert len(studio.images) == 2
    with pytest.raises(ValueError):
        studio.finish("H01", False, [])
    studio.delivered()
    fixed = studio.fit("overflow")
    assert fixed["pages"] == 1 and fixed["missing_text_layer"] == 0
    assert "within_5pt" not in fixed
    assert (studio.current / "search.json").exists()
    assert "size:11pt" in (studio.current / "trial.typ").read_text()
    studio.inspect()
    studio.delivered()
    with pytest.raises(ValueError):
        studio.finish("../x", False, [])
    studio.finish("H01", False, ["spill"])
    assert studio.selected == "H01"


def test_no_arbitrary_tools_or_code(studio):
    for request in (
        [],
        [{"name": "__init__", "arguments": "{}"}],
        [{"name": "compose", "arguments": "{}"}],
    ):
        with pytest.raises(ValueError):
            studio.dispatch(json.dumps(request), studio.tools(4))
    with pytest.raises(ValueError):
        Composition.model_validate({"streams": [], "code": "raw"})
    with pytest.raises(ValueError):
        studio.measure([0])


@pytest.mark.parametrize("reason", ["length", "tool_calls"])
def test_native_function_transport_private(monkeypatch, tmp_path, reason):
    cfg = VLMConfig(base_url="https://example.test", model="synthetic")
    marker = "private-test-marker"
    monkeypatch.setenv(cfg.api_key_env, marker)
    reply = {
        "choices": [
            {
                "finish_reason": reason,
                "message": {
                    "content": "unused",
                    "reasoning_content": marker,
                    "tool_calls": [
                        {"type": "function", "function": {"name": "measure", "arguments": "{}"}}
                    ],
                },
            }
        ]
    }

    def transport(req, timeout):
        assert json.loads(req.data)["tools"] == designer_tools()
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(vlm_client, "urlopen", transport)
    with vlm_client.record_model_calls(tmp_path):
        raw = vlm_client.call_mllm_vision(
            "test", [np.zeros((8, 8), np.uint8)], cfg, tools=designer_tools()
        )
    if reason == "length":
        assert raw is None
    else:
        assert json.loads(raw) == [{"name": "measure", "arguments": "{}"}]
    for f in tmp_path.glob("*.json"):
        assert marker not in f.read_text() and "reasoning_content" not in f.read_text()


@pytest.mark.parametrize("tab", [74, 115])
def test_paired_component_reflows_after_edit(tab):
    import pdfplumber
    import typst

    from bookrecon.typst_engine.components import paired_fields

    rows = [
        [x, y, x + 44, y + 9, s, 1]
        for x, y, s in [(10, 5, "A"), (tab, 5, "B"), (10, 22, "C"), (tab, 22, "D")]
    ]
    counts = []
    for label in ("A", "A longer field with editable words and extra text"):
        rows[0][4] = label
        piece = paired_fields([[1, 2], [3, 4]], rows, 3)
        src = f"#set page(width:180pt,height:300pt,margin:8pt)\n#({piece}.first())"
        with pdfplumber.open(io.BytesIO(typst.compile(src.encode()))) as doc:
            assert len(doc.pages) == 1
            chars = doc.pages[0].chars
            counts.append(next(c["top"] for c in chars if c["text"] == "D"))
            assert {c["text"] for c in chars} >= {"A", "B", "C", "D"}
    assert counts[1] > counts[0]
    with pytest.raises(ValueError):
        paired_fields([[1, 2], [3], [4]], rows, 3)


def test_formula_requires_local_evidence_and_escapes_typst(studio):
    from bookrecon.typst_engine.compiler import mitex_available

    studio.measure([])
    streams = [{"role": "body", "order": [1], "starts": [], "style": "formula"}]
    with pytest.raises(ValueError, match="measured"):
        studio.compose(streams=streams)
    if mitex_available():
        studio.drafts = {1: r"x^2+1"}
        result = studio.compose(streams=streams)
        assert result["pages"] == 1
        assert 'mitex("x^2+1")' in (studio.current / "trial.typ").read_text()
        assert json.loads((studio.current / "graph.json").read_text())["formulas"] == {"1": "x^2+1"}


def test_repeated_bad_order_does_not_overwrite_trial(studio):
    studio.measure([])
    graph = [{"role": "body", "order": [1], "starts": []}]
    studio.compose(streams=graph)
    old = studio.current
    studio.inspect()
    studio.delivered()
    with pytest.raises(ValueError):
        studio.refit("duplicate", first=1, order=[1, 1])
    with pytest.raises(ValueError):
        studio.compose(streams=graph)
    assert studio.current == studio.viewed == old


def test_math_edits_are_scoped_reversible_and_require_inspection(studio):
    from bookrecon.typst_engine.compiler import mitex_available

    if not mitex_available():
        pytest.skip("optional MiTeX package missing")
    studio.measure([])
    studio.drafts = {1: "x"}
    studio.compose(streams=[{"role": "body", "style": "formula", "order": [1], "starts": []}])
    first = studio.current
    patch = {"region": 1, "latex": "y"}
    with pytest.raises(ValueError, match="inspect"):
        studio.correct("variable", [patch])
    studio.inspect()
    studio.delivered()
    for patches in (
        [patch, patch],
        [dict(patch, region=2)],
        [],
        [dict(patch, latex="#eval()")],
        [dict(patch, latex="x")],
    ):
        with pytest.raises(ValueError):
            studio.correct("invalid", patches)
        assert studio.drafts == {1: "x"} and studio.current == first
    studio.correct("variable", [patch])
    assert studio.drafts == {1: "y"}
    assert json.loads((first / "graph.json").read_text())["formulas"] == {"1": "x"}
    assert [t["function"]["name"] for t in studio.tools(4)] == ["inspect"]
    studio.inspect()
    studio.delivered()
    assert not studio.finish(first.name, True, ["contradictory"])["consistent_positive"]


def test_matrix_counts_are_diagnostic():
    from bookrecon.measure.components import matrix_columns

    assert matrix_columns(r"\begin{bmatrix}x\\y\\\end{bmatrix}") == [[1, 1]]
    assert matrix_columns(r"\begin{matrix}a&b\\c\&d\end{matrix}") == [[2, 1]]
    assert matrix_columns("x+y") == []


def test_endings_handle_ambiguous_text_and_wrap_drift(studio):
    from scripts.audits.a10.breaks import endings

    lines = ["abcdefgh", "ijklmnop", "qrstuvwx", "yz012345"]
    assert endings(lines, lines)["matched"] == 4
    assert (
        endings(lines, ["abcdef", "ghijklmn", "opqrstuv", "wxyz012345"])["median_distance_chars"]
        == 2
    )
    assert endings(lines, 2 * lines)["median_distance_chars"] is None
    assert endings(["aaaa"], ["aaaaa"])["found"] == 0
    assert endings(2 * lines, lines)["source"] == 0


def test_reviewer_checks_pdf_before_model_request(studio):
    from scripts.audits.a10.review import review

    studio.measure([])
    studio.compose(streams=[{"role": "body", "order": [1], "starts": []}])
    studio.inspect()
    studio.delivered()
    studio.finish("H01", False, ["spill"])
    (studio.d / "status.json").write_text(
        json.dumps({"completed": True, "selected": studio.selected})
    )
    img = studio.current / "render-001.png"
    changed = cv2.imread(str(img))
    changed[0, 0] ^= 255
    cv2.imwrite(str(img), changed)
    with pytest.raises(ValueError, match="evidence changed"):
        review(studio.d, None)


@pytest.mark.parametrize("em,gap", [(10, 13), (14, 29)])
def test_relative_separator_moves_with_text(em, gap):
    import pdfplumber
    import typst

    from bookrecon.measure.components import field_evidence
    from bookrecon.typst_engine.components import spaced_fields

    rows = [
        [x, y, x + width, y + em, text, 1]
        for x, y, width, text in [
            (5, 3, 17, "A"),
            (22 + gap, 3, 12, "B"),
            (5, 31, 45, "C"),
            (50 + gap, 31, 16, "D"),
        ]
    ]
    hints = field_evidence(
        [[1, [], None, [[i + 1, row[4]] for i, row in enumerate(rows)]]], rows, em
    )
    assert len(hints) == 2 and hints[0][3] == hints[1][3] and hints[0][4] != hints[1][4]
    positions = []
    for value in ("A", "A very long label"):
        rows[0][4] = value
        source = spaced_fields([[1, 2], [3, 4]], rows, em)
        code = f"#set text(size:{em}pt)\n#(({source}).join([]))"
        with pdfplumber.open(io.BytesIO(typst.compile(code.encode()))) as doc:
            pos = {c["text"]: c["x0"] for c in doc.pages[0].chars}
            positions.append((pos["B"], pos["D"]))
    assert positions[1][0] > positions[0][0] and positions[1][1] == positions[0][1]
    rows[3][0] += 2 * em
    with pytest.raises(ValueError, match="inconsistent"):
        spaced_fields([[1, 2], [3, 4]], rows, em)


def test_proof_reopens_and_checks_spills_and_digests(studio):
    import hashlib

    from scripts.audits.a10.assemble import assemble

    studio.measure([])
    studio.compose(streams=[{"role": "body", "order": [1], "starts": [1]}])
    pdf = studio.current / "trial.pdf"
    checks = json.loads((studio.current / "checks.json").read_text())
    (studio.d / "status.json").write_text(json.dumps({"completed": True, "selected": "H01"}))
    (studio.d / "review.json").write_text(
        json.dumps(
            {
                "selected": "H01",
                "visual": {},
                "checks": checks,
                "digest": hashlib.sha256(pdf.read_bytes()).hexdigest(),
            }
        )
    )
    root = studio.d / "run"
    root.mkdir()
    (root / "split.json").write_text('["sample"]')
    (root / "0").symlink_to(studio.d, target_is_directory=True)
    result = assemble(root)
    assert result["pages"] == 2 and result["trials"][0]["range"] == [1, 2]
    assert result["accepted"] is False and not (root / "book.pdf").exists()
    pdf.write_bytes(b"changed")
    other = studio.d / "other"
    other.mkdir()
    (other / "split.json").write_text('["sample"]')
    (other / "0").symlink_to(studio.d, target_is_directory=True)
    with pytest.raises(ValueError, match="changed PDF"):
        assemble(other)
