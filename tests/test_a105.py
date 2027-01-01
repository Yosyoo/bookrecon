"""Synthetic capacity constraints and metrology checks."""

import numpy as np
import pytest

from bookrecon.ir.experimental_grid import walk
from bookrecon.ir.measured_tracks import measured_tracks
from bookrecon.ir.publication import Mark, annotate
from bookrecon.measure.type_shape import strip_shape


def test_measured_grid_preserves_image_and_chosen_order():
    boxes = {"R1": [8, 9, 70, 90], "R2": [75, 5, 146, 25], "I1": [76, 26, 144, 90]}
    tree = measured_tracks("x(R1,y(R2,I1))", boxes, [150, 95], 10, {})
    leaves = [(n, w, h) for n, w, h in walk(tree, 150, 95) if n != "_"]
    assert [n for n, _, _ in leaves] == ["R1", "R2", "I1"]
    assert leaves[2][1] >= 68 and leaves[2][2] >= 64
    with pytest.raises(ValueError, match="change topology"):
        measured_tracks("x(R1,y(R2,I1))", boxes, [100, 60], 10, {})


@pytest.mark.parametrize("tree", ["x(R1,R1)", "read(R1)", "x(R1,../file)", "x(R1,R9)", "x(R1)"])
def test_invalid_measured_tree(tree):
    with pytest.raises(ValueError):
        measured_tracks(tree, {"R1": [10, 10, 50, 50]}, [100, 100], 10, {})


def test_occurrence_is_explicit_with_no_generated_text():
    text = ["abc abc", "abc"]
    mark = Mark(phrase="abc", effect="sup", occurrence=3)
    assert annotate(text, [mark]) == [[("abc abc", None)], [("abc", "sup")]]
    with pytest.raises(ValueError):
        annotate(text, [Mark(phrase="abc", effect="sup")])
    with pytest.raises(ValueError):
        annotate(text, [mark.model_copy(update={"occurrence": 4})])


def test_bounded_registration_preserves_different_glyph_shapes():
    strip = np.full((28, 200), 255, np.uint8)
    for x in range(6, 185, 20):
        strip[4:24, x : x + 4] = 0
        strip[4:9, x : x + 14] = 0
    shifted = strip.copy()
    shifted[:, 64:140] = np.roll(strip[:, 64:140], 2, axis=1)
    result = strip_shape(strip, shifted)
    assert result["shape"] < result["unregistered"]
    assert result["shape"] < strip_shape(strip, np.flipud(strip))["shape"]
    with pytest.raises(ValueError):
        strip_shape(strip, np.zeros_like(strip))
