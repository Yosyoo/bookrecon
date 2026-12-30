import math

import pytest

from bookrecon.solver.identifiability import choose, feasible, gain


def test_gapped_absolute_support():
    losses = {1: 0.02, 2: 0.4, 3: 0.01, 4: 0.1}
    assert feasible(losses, 0.02) == (1, 3)
    assert feasible(losses, 0) == ()
    for bad in (float("nan"), -1, math.inf):
        with pytest.raises(ValueError):
            feasible({1: bad}, 1)


def test_entropy_cost_and_early_stop():
    support = (1, 2, 3, 4)
    pages = {
        k: dict(zip(support, labels, strict=True))
        for k, labels in (
            ("same", "AAAA"),
            ("balanced", "AABB"),
            ("skew", "ABBB"),
            ("perfect", "ABCD"),
        )
    }
    assert gain(support, pages["balanced"]) == 1
    assert choose(support, pages) == "perfect"
    assert choose(support, pages, {p: 3 if p == "perfect" else 1 for p in pages}) == "balanced"
    assert choose((2,), pages) is None
    assert choose((1, 2), {"balanced": pages["balanced"]}) is None
    with pytest.raises(ValueError):
        choose(support, pages, dict.fromkeys(pages, 0))


@pytest.mark.parametrize("shift", [0, 7, 100])
def test_adaptive_selection_uses_surviving_hypotheses(shift):
    h = tuple(i + shift for i in range(4))
    pages = {k: dict(zip(h, v, strict=True)) for k, v in enumerate(["ABBB", "AABB", "AAAB"])}
    assert choose(h, pages) == 1
    assert choose(h[:2], pages) == 0
    assert choose(h[2:], pages) == 2


@pytest.mark.parametrize("dx", [0, 3, 6])
def test_consensus_robust_to_one_overhanging_glyph(dx, monkeypatch):
    from pathlib import Path

    import numpy as np

    from bookrecon.ir.book import (
        BookIR,
        ContentStream,
        Design,
        InlineRun,
        Master,
        Region,
        RegionGraph,
        Sheet,
    )

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from scripts.audits.a9.invert import consensus, vary

    book = BookIR(
        design=Design(width=200, height=130, margin=10, gutter=10),
        masters={
            "page": Master(
                graph=RegionGraph(
                    columns=[85, 85], rows=[1], regions=[Region(x=0, y=0), Region(x=1, y=0)]
                )
            )
        },
        sheets=[Sheet(master="page", frames=["a", "b"])],
        streams={
            "body": ContentStream(frames=["a", "b"], paragraphs=[[InlineRun(text="Synthetic")]])
        },
    )
    img = np.full((390, 600), 255, np.uint8)
    for y in range(30, 330, 30):
        for x in (30, 315):
            img[y : y + 14, x : x + 238] = 0
    img[30:44, 315 - dx : 315] = 0
    result = consensus(book, img)
    assert result.masters["page"].graph.columns == [85, 85]
    assert vary(result, 13).masters["page"].graph.columns == [82, 85]
    assert result.design.gutter == 10
