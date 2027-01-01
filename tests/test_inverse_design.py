"""Independent truth and closed publication interfaces. All layouts are synthetic."""

from io import BytesIO

import cv2
import numpy as np
import pdfplumber
import pytest
import typst

from bookrecon.bench.flow_truth import compare_truth
from bookrecon.glyphs.role_font_matcher import _family_matches_embedded
from bookrecon.ir.publication import Mark, annotate, relative_program
from bookrecon.solver.imprint import Impression, face_distance
from bookrecon.typst_engine.components import rich_opportunities


@pytest.mark.parametrize("axis", [(85, 0), (0, 85), (70, 70)])
def test_direction_checks_reversed_arrows_and_abstains_on_lines(axis):
    from scripts.audits.a93.direction import audit_direction

    center = np.array([118, 118])
    a, b = tuple(center - axis), tuple(center + axis)
    plain = np.full((236, 236), 255, np.uint8)
    src = cv2.arrowedLine(plain.copy(), a, b, 0, 3, tipLength=0.12)
    rev = cv2.arrowedLine(plain.copy(), b, a, 0, 3, tipLength=0.12)
    assert audit_direction(src, src)["consistent"] is True
    assert audit_direction(src, rev)["consistent"] is False
    assert audit_direction(src, cv2.line(plain, a, b, 0, 3))["consistent"] is None


def test_distinct_source_han_families_and_localized_names():
    assert not _family_matches_embedded(
        "Source Han Serif CN", "Source Han Serif", ["SourceHanSansCN-Regular"]
    )
    assert _family_matches_embedded("霞鶩文楷", "霞鶩文楷", ["LXGWWenKai-Regular"])


@pytest.mark.parametrize("factor", [0.01, 1, 100])
def test_relative_grid_edit_is_in_points(factor):
    from scripts.audits.a10.inverse import slots

    tree = ["x", [factor, 8 * factor, factor], ["_", "R1", "_"]]
    assert dict(slots(tree, [0, 0, 100, 100], {"R1": -6}))["R1"] == pytest.approx([13, 0, 87, 100])
    with pytest.raises(ValueError):
        list(slots(tree, [0, 0, 100, 100], {"R1": -120}))


def test_page_translation_is_shared_and_cannot_hide_drift():
    gray = np.full((124, 200), 240, np.uint8)
    gray[10:100:18, 10:132] = 30
    img = Impression.observe(gray, [(0, 0, 180, 120)], 15)
    assert img.pitch(17) == pytest.approx(18, abs=0.1)
    shifted = np.roll(gray, (4, -2), axis=(0, 1))
    assert img.compare(shifted)["loss"] == pytest.approx(0, abs=1e-5)
    shifted[50:] = np.roll(shifted[50:], 3, axis=0)
    assert img.compare(shifted)["loss"] > 0.1
    with pytest.raises(ValueError):
        img.compare(np.zeros_like(gray))


def test_contrast_is_not_weight():
    gray = np.full((32, 64), 230, np.uint8)
    gray[4:24, 3:54:5] = 20
    lighter = np.maximum(110, gray)
    assert face_distance(gray, lighter)["shape"] == pytest.approx(0)
    heavier = gray.copy()
    heavier[4:24, 4:55:5] = 20
    assert face_distance(gray, heavier)["density_delta"] > 0.1


def test_independent_baseline_translation_and_missing_content():
    def pdf(margin, content):
        return BytesIO(
            typst.compile(f"#set page(width:220pt,margin:{margin}pt)\n{content}".encode())
        )

    text = "office AV wide iii"
    same = compare_truth(pdf(15, text), pdf(24, text))
    assert same["within_01pt"] == same["characters"][0]
    assert same["translation_pt"][0] == pytest.approx([9, 9], abs=0.01)
    shortened = compare_truth(pdf(15, text), pdf(15, "office iii"))
    assert shortened["ordered_match"] < shortened["characters"][0]


@pytest.mark.parametrize(
    "bad",
    [
        '["x",[1,2],["R1","R1"]]',
        '["y",[1,2],["R1","file"]]',
        '["x",[1,NaN],["R1","_"]]',
        '["x",[1,true],["R1","_"]]',
        '"../"',
    ],
)
def test_grid_refuses_unsafe_or_repeated_leaves(bad):
    with pytest.raises(ValueError):
        relative_program(bad, {"R1"})


def test_rich_stream_is_editable_and_never_executes_quoted_text():
    from pathlib import Path

    text = 'note #panic("x") group bold tail'
    marks = [Mark(phrase="bold", effect="bold"), Mark(phrase="group", effect="italic")]
    parts = annotate([text], marks)[0]
    assert "".join(p for p, _ in parts) == text
    with pytest.raises(ValueError):
        annotate([text, text], marks)
    with pytest.raises(ValueError):
        annotate([text], marks + [Mark(phrase="old", effect="sub")])
    lines = []
    for w in (240, 104):
        chunk = rich_opportunities([text], marks)[0]
        code = Path("src/bookrecon/typst_engine/thread.typ").read_text(encoding="utf-8")
        code += f"\n#set page(width:{w}pt,height:200pt,margin:3pt)\n#(({chunk}).join([]))"
        with pdfplumber.open(BytesIO(typst.compile(code.encode()))) as doc:
            chars = doc.pages[0].chars
            assert any("Bold" in c["fontname"] for c in chars)
            assert any("Italic" in c["fontname"] for c in chars)
            assert "panic" in "".join(c["text"] for c in chars)
            lines.append(len(doc.pages[0].extract_text_lines()))
    assert lines[1] > lines[0]


def test_joint_rejects_peer_damage_and_preserves_fonts():
    from scripts.audits.a10.inverse import Style
    from scripts.audits.a10.joint import search

    origin = Style(10, 15, 0)

    def evaluate(s):
        return [2 + s.width, 2 - s.width], [s.width > 0], s.width == 0

    best, stats = search(origin, [Style(10, 15, 0, weight=700)], evaluate, budget=38)
    assert best == origin
    assert stats["probes"] <= 38 and stats["topologies"] == 2
    assert len(stats["alternatives"]) == 2
