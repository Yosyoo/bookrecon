"""Native compositor contract checks that the previous run-based layout failed."""

import pytest
from pydantic import ValidationError

from bookrecon.fonts import discover_fonts
from bookrecon.native_engine import compose_document
from bookrecon.native_layout import compose_line, text_box
from bookrecon.native_math import math_box
from bookrecon.native_models import (
    GapSpec,
    Landmark,
    MathAtom,
    MathNode,
    NativeDocument,
    NativeLineSpec,
    NativePage,
    NativeTextStyle,
    TextAtom,
)


@pytest.fixture(scope="module")
def document():
    fonts = discover_fonts()
    styles = {
        "body": NativeTextStyle(
            id="body",
            font_id="cjk-serif",
            latin_font_id="latin-serif",
            math_font_id="math-serif",
            size_bp=12,
            tracking_em=0.07,
        ),
        "latin": NativeTextStyle(id="latin", font_id="latin-serif", size_bp=18),
    }
    return NativeDocument(
        id="contract", fonts=fonts, styles=styles, pages=[NativePage(id="p", width=300, height=200)]
    )


@pytest.mark.parametrize(
    "text,parts,style",
    [
        ("的定义域", ["的定", "义域"], "body"),
        ("AV", ["A", "V"], "latin"),
        ("office", ["of", "fice"], "latin"),
        ("中文mixed文字", ["中文mi", "xed文字"], "body"),
    ],
)
def test_semantic_partition_does_not_change_shaping(document, text, parts, style):
    whole = NativeLineSpec(
        id="line", origin=(10, 30), style_id=style, atoms=[TextAtom(id="whole", text=text)]
    )
    split = whole.model_copy(
        update={"atoms": [TextAtom(id=str(i), text=p) for i, p in enumerate(parts)]}
    )
    placed, metrics = compose_line(whole, document)
    other, other_metrics = compose_line(split, document)
    assert placed == other
    assert metrics["width"] == other_metrics["width"]
    assert metrics["glyph_scale_x"] == metrics["glyph_scale_y"] == 1


def test_math_boundary_glue_is_explicit_and_active(document):
    line = NativeLineSpec(
        id="l",
        origin=(0, 20),
        style_id="body",
        atoms=[TextAtom(id="c", text="数"), MathAtom(id="m", expression=MathNode(text="2"))],
    )
    d0 = document.model_copy(deep=True)
    d0.styles["body"].math_gap_em = 0
    d1 = document.model_copy(deep=True)
    d1.styles["body"].math_gap_em = 0.5
    _, m0 = compose_line(line, d0)
    _, m1 = compose_line(line, d1)
    assert m1["atoms"]["m"]["start"] - m0["atoms"]["m"]["start"] == pytest.approx(6)
    assert m1["width"] - m0["width"] == pytest.approx(6)


def test_style_identity_alone_cannot_change_kerning(document):
    changed = document.model_copy(deep=True)
    changed.styles["copy"] = changed.styles["latin"].model_copy(update={"id": "copy"})
    whole = NativeLineSpec(
        id="l", origin=(0, 20), style_id="latin", atoms=[TextAtom(id="a", text="AV")]
    )
    split = whole.model_copy(
        update={"atoms": [TextAtom(id="a", text="A"), TextAtom(id="b", text="V", style_id="copy")]}
    )
    assert compose_line(whole, changed)[0] == compose_line(split, changed)[0]


def test_cjk_latin_glue_independent_of_font_switch(document):
    style = document.styles["body"].model_copy(
        update={"latin_font_id": None, "cjk_latin_gap_em": 0}
    )
    zero = text_box("中A文", style, document)
    added = text_box("中A文", style.model_copy(update={"cjk_latin_gap_em": 0.5}), document)
    assert added.width - zero.width == pytest.approx(12)


def test_bounded_glue_fits_landmarks_without_content_or_glyph_changes(document):
    atoms = [TextAtom(id="a", text="原"), TextAtom(id="b", text="书")]
    line = NativeLineSpec(
        id="l",
        origin=(10, 20),
        style_id="body",
        atoms=atoms,
        gaps=[GapSpec(after_atom_id="a", natural_bp=1, min_bp=0, max_bp=4)],
        landmarks=[Landmark(atom_id="b", x=25, tolerance_bp=0.01)],
        target_width=27,
    )
    before = line.model_dump()
    _, metrics = compose_line(line, document)
    assert metrics["gaps_bp"][0] == pytest.approx(3, abs=0.001)
    assert all(c["satisfied"] for c in metrics["constraints"])
    assert line.model_dump() == before
    impossible = line.model_copy(update={"target_width": 100})
    _, m2 = compose_line(impossible, document)
    assert m2["gaps_bp"][0] <= 4
    assert any(not c["satisfied"] for c in m2["constraints"])


def test_ligature_internal_anchor_is_not_fabricated(document):
    line = NativeLineSpec(
        id="l",
        origin=(0, 20),
        style_id="latin",
        atoms=[TextAtom(id="a", text="f"), TextAtom(id="b", text="fi")],
        landmarks=[Landmark(atom_id="b", x=5)],
    )
    with pytest.raises(ValueError, match="inside a shaped ligature"):
        compose_line(line, document)


def test_native_fraction_optical_size_independent_of_physical_line(document):
    fraction = MathNode(kind="fraction", children=[MathNode(text="5"), MathNode(text="7")])
    style = document.styles["body"]
    text = math_box(fraction, style, document, "text")
    display = math_box(fraction, style, document, "display")
    sizes = lambda box: [i["size"] for i in box.items if i["type"] == "glyphs"]
    assert sizes(text) == pytest.approx([8.4, 8.4])
    assert sizes(display) == [12, 12]
    assert len([i for i in display.items if i["type"] == "path"]) == 1
    assert all(i["type"] != "image" for i in display.items)


def test_identifier_variant_uses_italic_glyph_but_preserves_source_unicode(document):
    style = document.styles["body"]
    upright = math_box(MathNode(kind="operator", text="x"), style, document)
    italic = math_box(MathNode(kind="identifier", text="x"), style, document)
    assert upright.items[0]["glyphs"][0]["glyph_id"] != italic.items[0]["glyphs"][0]["glyph_id"]
    assert italic.items[0]["glyphs"][0]["unicode"] == "x"
    aliases = math_box(MathNode(kind="identifier", text="x𝑥"), style, document)
    assert [g["unicode"] for i in aliases.items for g in i["glyphs"]] == ["x", "𝑥"]


@pytest.mark.parametrize("scale", [0.0001, 1000])
def test_script_scale_cannot_create_unreadable_or_page_sized_glyphs(document, scale):
    with pytest.raises(ValidationError, match="scale must be between"):
        MathNode(
            kind="scripts",
            children=[MathNode(text="x"), MathNode(text="2")],
            parameters={"scale": scale},
        )


def test_recursive_effective_math_size_has_a_lower_bound(document):
    node = MathNode(text="2")
    for _ in range(8):
        node = MathNode(
            kind="scripts", children=[MathNode(text="x"), node], parameters={"scale": 0.3}
        )
    with pytest.raises(ValueError, match="Effective math size"):
        math_box(node, document.styles["body"], document)


def test_bbox_center_uses_measured_box_not_ocr_bottom(document):
    line = NativeLineSpec(
        id="l",
        origin=(10, 100),
        style_id="body",
        vertical_anchor="bbox_center",
        source_bbox=(10, 50, 40, 80),
        atoms=[
            MathAtom(
                id="f",
                expression=MathNode(
                    kind="fraction", children=[MathNode(text="5"), MathNode(text="7")]
                ),
            )
        ],
    )
    _, metric = compose_line(line, document)
    assert (metric["top"] + metric["bottom"]) / 2 == pytest.approx(65)


def test_word_spacing_changes_space_advance_not_glyph_shapes(document):
    style = document.styles["latin"]
    natural = text_box("A V", style, document)
    doubled = text_box("A V", style.model_copy(update={"word_space": 2}), document)
    assert doubled.width > natural.width
    assert [g["glyph_id"] for i in natural.items for g in i["glyphs"]] == [
        g["glyph_id"] for i in doubled.items for g in i["glyphs"]
    ]


def test_chinese_ambiguous_punctuation_uses_declared_cjk_font(document):
    style = document.styles["body"]
    box = text_box("中“文”中", style, document)
    assert {item["font_id"] for item in box.items} == {"cjk-serif"}
    western = text_box("中“文”中", style.model_copy(update={"cjk_punctuation": ""}), document)
    assert "latin-serif" in {item["font_id"] for item in western.items}


def test_unknown_page_and_bad_content_references_rejected(document):
    with pytest.raises(ValueError, match="Unknown page"):
        compose_document(document, ["missing"])
    with pytest.raises(ValidationError, match="invalid child"):
        MathNode(kind="fraction", children=[MathNode(text="2")])
    with pytest.raises(ValidationError, match="unknown atom"):
        NativeLineSpec(
            id="bad",
            origin=(0, 0),
            style_id="body",
            atoms=[TextAtom(id="a", text="x")],
            landmarks=[Landmark(atom_id="b", x=1)],
        )


def test_stable_paint_order_is_explicit_not_author_list_order(document):
    from bookrecon.native_models import AbsoluteTextSpec

    changed = document.model_copy(deep=True)
    changed.pages[0].items = [
        AbsoluteTextSpec(id="front", text="前", style_id="body", origin=(0, 20), layer=10),
        AbsoluteTextSpec(id="back1", text="一", style_id="body", origin=(0, 20), layer=0),
        AbsoluteTextSpec(id="back2", text="二", style_id="body", origin=(0, 20), layer=0),
    ]
    pages, _ = compose_document(changed)
    assert [i["owner_id"] for i in pages[0]["items"]] == ["back1", "back2", "front"]


def test_ink_width_is_distinct_from_typographic_advance(document):
    line = NativeLineSpec(
        id="ink",
        origin=(0, 20),
        style_id="latin",
        atoms=[TextAtom(id="a", text="i"), TextAtom(id="b", text="i")],
        gaps=[GapSpec(after_atom_id="a", natural_bp=2, min_bp=0, max_bp=20)],
        target_width=12,
        target_width_kind="ink",
    )
    _, metric = compose_line(line, document)
    assert metric["ink_width"] == pytest.approx(12, abs=0.01)
    assert metric["width"] != pytest.approx(12, abs=0.01)
    assert metric["constraints"][0]["measurement_kind"] == "ink"
    assert metric["constraints"][0]["satisfied"]


def test_row_tracking_residual_changes_advances_preserving_ink_and_content(document):
    line = NativeLineSpec(
        id="r", origin=(10, 30), style_id="body", atoms=[TextAtom(id="a", text="中文例")]
    )
    base_items, base = compose_line(line, document)
    items, adjusted = compose_line(
        line.model_copy(update={"cjk_tracking_adjust_em": 0.035}), document
    )
    assert adjusted["width"] - base["width"] == pytest.approx(2 * 0.035 * 12)
    for original, new in zip(base_items[0]["glyphs"], items[0]["glyphs"], strict=True):
        assert original["unicode"] == new["unicode"]
        assert new["ink_bounds"][2] - new["ink_bounds"][0] == pytest.approx(
            original["ink_bounds"][2] - original["ink_bounds"][0]
        )
