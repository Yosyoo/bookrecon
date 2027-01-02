"""Synthetic capacity constraints and metrology checks."""

import numpy as np
import pytest

from bookrecon.ir.experimental_grid import walk
from bookrecon.ir.measured_tracks import measured_tracks
from bookrecon.ir.publication import Mark, annotate
from bookrecon.measure.type_shape import strip_shape


def test_clearance_has_no_permission_for_neighbor_or_frame_overlap():
    from scripts.audits.a10.ownership import clearance

    ink = np.ones((6, 10), dtype=bool)
    rects = [("R1", [0, 0, 2, 3]), ("R2", [2, 0, 4, 3]), ("R3", [4, 0, 5, 3])]
    mask, neighbors = clearance(ink, rects, {1})
    assert not mask[:5, :8].any() and mask[:, 8:].all()
    assert neighbors == {"R2": 20, "R3": 10}
    assert ink.all()
    assert np.array_equal(mask, clearance(ink, reversed(rects), {1})[0])


def test_swap_holds_geometry_fixed_and_splits_family_and_weight():
    from dataclasses import replace

    from scripts.audits.a10.face_swap import contrasts
    from scripts.audits.a10.inverse import Style

    control = Style(12, 17, 0.2, width=3, family="A", weight=500, indent=1)
    pick = {"family": "B", "weight": 400}
    assert contrasts(control, [pick, pick]) == [
        replace(control, **pick),
        replace(control, family="B"),
        replace(control, weight=400),
    ]


def test_crops_keep_edges_and_overlap():
    from scripts.audits.a10.tiles import panels

    rgb = np.arange(23 * 27 * 3, dtype=np.uint8).reshape(23, 27, 3)
    tiles = list(panels(rgb, rgb))
    assert len(tiles) == 4
    for tile in tiles:
        assert np.array_equal(tile[:, :15], tile[:, -15:])
    assert np.array_equal(tiles[-1][:, -15:], rgb[-13:, -15:])
    assert np.array_equal(tiles[0][-3:, :15], tiles[2][:3, :15])


@pytest.mark.parametrize("key", ["fonts", "model"])
def test_comparison_refuses_unmatched_controls(tmp_path, key):
    import json

    from scripts.audits.a10.compare import compare

    paths = [tmp_path / "a", tmp_path / "b"]
    for i, path in enumerate(paths):
        path.mkdir()
        protocol = {"inputs": {}, "budget": 12, "arms": [], key: str(i)}
        (path / "protocol.json").write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="model/font"):
        compare(paths)


def test_optional_hint_is_legal_and_respects_natural_padding():
    from bookrecon.ir.measured_tracks import sketch

    boxes = {f"R{i + 1}": [15, 5 + 20 * i, 100, 20 + 20 * i] for i in range(12)}
    text = sketch(boxes, [120, 250], 10)
    assert text.startswith("auto:y(")
    tree = measured_tracks(text[5:], boxes, [120, 250], 10, {})
    assert [n for n, _, _ in walk(tree, 120, 250) if n != "_"] == list(boxes)
    result = measured_tracks("x(R1,_)", {"R1": boxes["R1"]}, [120, 250], 10, {})
    assert [n for n, _, _ in walk(result, 120, 250) if n != "_"] == ["R1"]


def test_restoration_requires_prior_authorization_and_unchanged_neighbors(tmp_path):
    import hashlib
    import json

    import typst

    from scripts.audits.a10.ownership import render, restored

    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    before = typst.compile(b"#set page(width:60pt,height:60pt,margin:2pt)\nTest")
    after = typst.compile(b"#set page(width:60pt,height:60pt,margin:2pt)\n#hide[Test]")
    (old / "trial.pdf").write_bytes(before)
    (new / "trial.pdf").write_bytes(after)
    mask = np.any(render(before) != render(after), axis=2)
    total = int(mask.sum())
    assert total > 0
    (new / "scope.json").write_text(json.dumps({"other_frames_changed": False, "owned": [1]}))
    (new / "frozen-scope.json").write_text(
        json.dumps(
            {
                "owned": [1],
                "source_digest": hashlib.sha256(before).hexdigest(),
                "mask_digest": hashlib.sha256(mask.tobytes()).hexdigest(),
            }
        )
    )
    details = {"control_changes": 0, "outside_changed_pixels": total, "old_overhang_removed": total}
    assert not restored(old, new, details, np.ones_like(mask))
    assert not restored(old, new, {**details, "control_changes": 1}, mask)
    assert restored(old, new, details, mask)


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
