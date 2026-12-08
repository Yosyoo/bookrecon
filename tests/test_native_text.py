import pytest

from bookrecon.fonts import discover_fonts
from bookrecon.native_text import NativeTextError, shape_text


@pytest.fixture(scope="module")
def fonts():
    result = discover_fonts()
    if not {"cjk-serif", "latin-serif"} <= result.keys():
        pytest.skip("No explicit Chinese/Latin test fonts installed")
    return result


def test_real_harfbuzz_kerning_ligature_and_unicode_clusters(fonts):
    normal = shape_text("AV", fonts["latin-serif"], 10, script="Latn", language="en")
    unkerned = shape_text("AV", fonts["latin-serif"], 10, features={"kern": 0}, script="Latn")
    assert normal.x_advance < unkerned.x_advance - 0.5
    assert sum(g.x_advance for g in normal.glyphs) == normal.x_advance
    ligature = shape_text("office", fonts["latin-serif"], 10, script="Latn")
    assert "".join(g.unicode for g in ligature.glyphs) == "office"
    ffi = next(g for g in ligature.glyphs if g.unicode == "ffi")
    assert (ffi.cluster, ffi.cluster_end) == (1, 4)
    assert ffi.ink_bounds and ffi.ink_bounds[2] > ffi.ink_bounds[0]
    assert ffi.x_advance == pytest.approx(ffi.font_units[0] * 10 / ligature.upem)


def test_cjk_aliases_keep_distinct_source_unicode_and_real_ink(fonts):
    span = shape_text("中文①➀", fonts["cjk-serif"], 12, script="Hani")
    assert [g.cluster for g in span.glyphs] == [0, 1, 2, 3]
    assert [g.unicode for g in span.glyphs] == list("中文①➀")
    assert span.glyphs[-1].glyph_id == span.glyphs[-2].glyph_id
    assert span.x_advance == pytest.approx(48)
    assert span.ink_bounds[2] <= 48
    assert span.font_sha256 == fonts["cjk-serif"].sha256
    assert span.size == 12 and span.upem > 0


def test_combining_cluster_and_empty_span(fonts):
    span = shape_text("e\u0301", fonts["latin-serif"], 11, script="Latn")
    assert "".join(g.unicode for g in span.glyphs) == "e\u0301"
    assert span.glyphs[0].cluster == 0 and span.glyphs[0].cluster_end == 2
    empty = shape_text("", fonts["latin-serif"], 11)
    assert empty.glyphs == () and empty.x_advance == 0 and empty.ink_bounds is None


def test_missing_glyph_and_invalid_fixed_span_fail_explicitly(fonts):
    with pytest.raises(NativeTextError, match="notdef"):
        shape_text("\U0010fffd", fonts["latin-serif"], 10)
    for text in ["one\ntwo", "text\tvalue", "\ud800"]:
        with pytest.raises(NativeTextError):
            shape_text(text, fonts["latin-serif"], 10)
    with pytest.raises(ValueError, match="hash"):
        shape_text("A", fonts["latin-serif"].model_copy(update={"sha256": "0" * 64}), 10)
