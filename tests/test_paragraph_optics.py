from dataclasses import replace

import numpy as np
import pytest

from bookrecon.solver.paragraph_optics import ParagraphOptics
from scripts.audits.a10.inverse import Style
from scripts.audits.a10.optical_fit import corrections, face_starts, refine


def paragraph():
    img = np.full((175, 240), 255, dtype=np.uint8)
    for i, (a, b) in enumerate([(40, 212), (12, 212), (12, 212), (12, 212), (12, 100)]):
        img[12 + i * 31 : 32 + i * 31, a:b] = 0
    return img


def test_aggregate_geometry_is_translation_invariant():
    img = paragraph()
    data = ParagraphOptics.measure(img, 2, 16)
    shifted = ParagraphOptics.measure(np.roll(img, (5, 7), axis=(0, 1)), 2, 16)
    assert data == shifted
    assert (data.bands, data.body_width, data.first_indent, data.terminal_width) == (5, 100, 14, 44)
    assert data.pitch == 15.5
    assert data.span() == 430
    assert data.advance_delta(replace(data, terminal_width=41), 7, 11) == 0.5
    assert data.advance_delta(replace(data, bands=6), 7, 11) is None
    assert data.advance_delta(replace(data, terminal_width=18), 7, 11) is None
    assert data.advance_delta(data, 2, 11) is None


def test_abstain_on_interruption_and_ragged_interiors():
    img = paragraph()
    for case in (img[:70], np.full_like(img, 255), img[:, :, None]):
        with pytest.raises(ValueError):
            ParagraphOptics.measure(case, 2, 16)
    img[74:94, 112:] = 255
    with pytest.raises(ValueError, match="justified"):
        ParagraphOptics.measure(img, 2, 16)
    img[74:94] = 255
    with pytest.raises(ValueError, match="pitch"):
        ParagraphOptics.measure(img, 2, 16)


def test_agent_reports_evidence_without_assigning_paragraph_semantics():
    from scripts.audits.a10.agent import Studio

    session = Studio.__new__(Studio)
    session.rows = [
        (1, (0, 0, 120, 87.5), "text", [[i, "sample"] for i in range(5)]),
        (2, (0, 0, 12, 12), "text", []),
    ]
    session.scan = np.repeat(paragraph()[:, :, None], 3, axis=2)
    session.scale = 2
    session.theme = {"pitch": 16}
    session.colors = {}
    session.state = {"measured": {}}
    session.measure([1])
    assert session.state["measured"][1]["ink_geometry_pt"] == {
        "pitch": 15.5,
        "width": 100,
        "first_offset": 14,
    }
    assert "streams" not in session.state
    session.scan.fill(255)
    session.measure([1])
    assert "ink_geometry_pt" not in session.state["measured"][1]


def test_face_proposals_respect_budget_and_keep_baseline_when_feedback_is_worse():
    s = Style(11, 16, 0)
    a = ParagraphOptics.measure(paragraph(), 2, 16)
    b = replace(a, first_indent=10, terminal_width=42)
    assert not list(corrections(None, b, s, 7))
    assert not list(corrections(replace(a, body_width=190), b, s, 7))
    options = list(corrections(a, b, s, 7))
    assert any(v.indent > s.indent and v.tracking > 0 for v in options)
    trials = {s: (0.1, a, b, 7), replace(s, weight=700): (0.2, a, b, 7)}
    assert {v.weight for v in face_starts(trials, 55)} == {400, 700}

    def evaluate(v):
        assert v not in trials
        trials[v] = (0.2, a, b, 7)

    best, stats = refine(s, trials, evaluate, 9, 55)
    assert best == s and stats["probes"] == len(trials) == 9
