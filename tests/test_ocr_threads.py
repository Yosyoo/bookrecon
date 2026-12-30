import numpy as np
import pytest

from bookrecon.ir.ocr_flow import recover, validate
from bookrecon.solver.ocr_profile import grid, loss, select


def group(ids, role="body", starts=None):
    return {"ids": ids, "role": role, "starts": starts or []}


def page(*groups, cont=False):
    return {"columns": 1, "indent": 2, "continues": cont, "groups": list(groups)}


def rows(*texts):
    return [[0, i * 10, 100, i * 10 + 8, t, 0.92] for i, t in enumerate(texts)]


@pytest.mark.parametrize("continued", [True, False])
def test_cross_page(continued):
    a = rows("north", "南", "note")
    b = rows("east", "甲", "乙")
    first = page(group([2, 1]), group([3], "footnote"))
    second = page(group([1, 3, 2], starts=[3]), cont=continued)
    validate([first, second], [a, b])
    stream, other = recover([(4, a, first), (5, b, second)])
    assert len(stream.paragraphs) == (2 if continued else 3)
    assert stream.paragraphs[0][0].text == ("南north east" if continued else "南north")
    assert stream.paragraphs[-1][0].source_ids == ["5:3", "5:2"]
    assert other["4:1"][1].paragraphs[0][0].text == "note"


@pytest.mark.parametrize("ids", [[1, 1], [0, 2], [1], [1, 3]])
def test_invalid(ids):
    with pytest.raises(ValueError):
        validate([page(group(ids))], [rows("a", "b")])


def test_selection_uses_only_pool_geometry():
    h = np.array([[100, 10, 0, 15, 0], [100, 10, 0, 15, 2]])
    f = np.array([[80, 100], [11, 11], [10, 25], [8, 10], [7, 9], [20, 0], [0.95, 0.98]])
    scores = select({"a": f[:, :1], "b": f[:, 1:]}, h)
    assert scores["a"] > scores["b"] == 0
    m = np.array([True, True])
    hyp = grid(f, m, 2)
    costs = loss(f, m, hyp, {"indent": 2})
    assert np.isfinite(costs).all()
    assert hyp[costs.argmin(), -1] == 2


def test_directed_joins_cross_notes_only_when_attached():
    from bookrecon.ir.ocr_flow import check_links

    items = [{"role": r} for r in ["body", "footnote", "folio", "body", "formula"]]
    a = {"order": list(range(5)), "links": [[1, 0]], "joins": [[0, 3]], "inline": [4]}
    check_links(a, items)
    for change in [
        {"links": []},
        {"joins": [[3, 0]]},
        {"inline": [-1]},
        {"order": [0, 1, 2, 2, 4]},
    ]:
        with pytest.raises(ValueError):
            check_links({**a, **change}, items)
