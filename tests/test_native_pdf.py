import io
import subprocess
from pathlib import Path

import pdfplumber
import pytest
from fontTools.cffLib import CFFFontSet
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont
from PIL import Image
from pypdf import PdfReader

from bookrecon.fonts import discover_fonts, file_sha256
from bookrecon.models import FontSpec
from bookrecon.native_pdf import NativePDFError, emit_native_pdf
from bookrecon.native_text import shape_text
from bookrecon.util import executable


@pytest.fixture(scope="module")
def fonts():
    result = discover_fonts()
    if not {"cjk-serif", "latin-serif"} <= result.keys():
        pytest.skip("No explicit Chinese/Latin test fonts installed")
    try:
        executable("pdftoppm")
        executable("pdftotext")
    except RuntimeError as error:
        pytest.skip(str(error))
    return result


def glyph_item(text, font, size, x, baseline, **kwargs):
    span = shape_text(text, font, size)
    glyphs = []
    pen_x = pen_y = 0
    for glyph in span.glyphs:
        glyphs.append(
            {
                "glyph_id": glyph.glyph_id,
                "unicode": glyph.unicode,
                "x": x + pen_x + glyph.x_offset,
                "y": baseline - pen_y - glyph.y_offset,
            }
        )
        pen_x += glyph.x_advance
        pen_y += glyph.y_advance
    return {"type": "glyphs", "font_id": font.id, "size": size, "glyphs": glyphs, **kwargs}


def raster(pdf, prefix, dpi=144):
    result = subprocess.run(
        [executable("pdftoppm"), "-png", "-r", str(dpi), "-singlefile", str(pdf), str(prefix)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert not result.stderr
    return Image.open(str(prefix) + ".png").convert("RGB")


def rectangle(x0, y0, x1, y1, color, **kwargs):
    return {
        "type": "path",
        "commands": [["M", x0, y0], ["L", x1, y0], ["L", x1, y1], ["L", x0, y1], ["Z"]],
        "stroke": None,
        "fill": color,
        **kwargs,
    }


def test_native_cff_aliases_ligatures_exact_text_and_glyph_outlines(fonts, tmp_path):
    chinese, latin = "中文正文①➀②➁", "office AV affine fi ffi"
    items = [
        glyph_item(chinese, fonts["cjk-serif"], 12, 30, 40),
        glyph_item(latin, fonts["latin-serif"], 12, 30, 80),
    ]
    pdf = emit_native_pdf(
        [{"id": "p", "width": 400, "height": 120, "items": items}], fonts, tmp_path / "native.pdf"
    )
    reader = PdfReader(pdf)
    text = reader.pages[0].extract_text()
    assert text == chinese + "\n" + latin
    extracted = subprocess.run(
        [executable("pdftotext"), pdf, "-"], check=True, capture_output=True, text=True
    )
    assert not extracted.stderr
    assert chinese in extracted.stdout and latin in extracted.stdout
    assert "\x00" not in text
    with pdfplumber.open(pdf) as measured:
        first = measured.pages[0].chars[0]
        assert first["matrix"][:4] == (1, 0, 0, 1)
        assert first["matrix"][4:] == pytest.approx((30, 80), abs=1e-6)
    font_object = next(
        ref.get_object()
        for ref in reader.pages[0]["/Resources"]["/Font"].values()
        if "SourceHan" in str(ref.get_object()["/BaseFont"])
    )
    assert font_object["/Encoding"] == "/Identity-H"
    descendant = font_object["/DescendantFonts"][0].get_object()
    assert descendant["/Subtype"] == "/CIDFontType0"
    program = descendant["/FontDescriptor"]["/FontFile3"].get_data()
    cff = CFFFontSet()
    cff.decompile(io.BytesIO(program), None)
    embedded = cff.topDictIndex[0]
    actual = BoundsPen(None)
    embedded.CharStrings["cid00001"].draw(actual)
    original_font = TTFont(fonts["cjk-serif"].path)
    original = BoundsPen(original_font.getGlyphSet())
    original_font.getGlyphSet()[original_font.getBestCmap()[ord("中")]].draw(original)
    assert actual.bounds == pytest.approx(original.bounds, abs=1e-7)
    original_font.close()
    image = raster(pdf, tmp_path / "native")
    assert sum(image.convert("L").crop((60, 50, 260, 90)).histogram()[:180]) > 200


def test_native_truetype_embedding_and_cluster_mapping(fonts, tmp_path):
    paths = [
        Path("C:/Windows/Fonts/times.ttf"),
        Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"),
    ]
    source = next((path for path in paths if path.exists()), None)
    if source is None:
        pytest.skip("No static TrueType fixture installed")
    font = FontSpec(id="ttf", path=str(source), sha256=file_sha256(source), role="latin")
    content = "office AV e\u0301 100%"
    item = glyph_item(content, font, 12, 20, 40)
    pdf = emit_native_pdf(
        [{"width": 300, "height": 80, "items": [item]}], {font.id: font}, tmp_path / "ttf.pdf"
    )
    reader = PdfReader(pdf)
    assert reader.pages[0].extract_text() == content
    obj = next(iter(reader.pages[0]["/Resources"]["/Font"].values())).get_object()
    child = obj["/DescendantFonts"][0].get_object()
    assert child["/Subtype"] == "/CIDFontType2" and "/CIDToGIDMap" in child
    assert "/FontFile2" in child["/FontDescriptor"]
    raster(pdf, tmp_path / "ttf")


def test_compound_page_clip_precedes_local_transform_and_quadratic_is_exact(fonts, tmp_path):
    outer = [["M", 15, 15], ["L", 95, 15], ["L", 95, 95], ["L", 15, 95], ["Z"]]
    hole = [["M", 45, 45], ["L", 65, 45], ["L", 65, 65], ["L", 45, 65], ["Z"]]
    clipped = rectangle(
        0,
        0,
        120,
        120,
        "FF0000",
        transform=[1, 0, 0, 1, 5, 0],
        clips=[{"commands": outer + hole, "fill_rule": "evenodd"}],
    )
    curve = {
        "type": "path",
        "commands": [["M", 5, 110], ["Q", 60, 95, 115, 110]],
        "stroke": "0000FF",
        "width": 1,
    }
    pdf = emit_native_pdf(
        [{"width": 120, "height": 120, "items": [clipped, curve]}], {}, tmp_path / "clips.pdf"
    )
    image = raster(pdf, tmp_path / "clips", dpi=72)
    assert image.getpixel((20, 20)) == (255, 0, 0)
    assert image.getpixel((50, 50)) == (255, 255, 255)
    assert image.getpixel((98, 20)) == (255, 255, 255)
    data = PdfReader(pdf).pages[0].get_contents().get_data()
    assert b"41.66666667 100 78.33333333 100 115 110 c" in data


def test_local_pdf_form_is_nonempty_vector_text_at_stable_layer(fonts, tmp_path):
    asset_item = glyph_item("LOCAL", fonts["latin-serif"], 10, 2, 15)
    local = emit_native_pdf(
        [{"width": 40, "height": 20, "items": [asset_item]}], fonts, tmp_path / "local.pdf"
    )
    # The pypdf ContentStream is false as a dictionary even when nonempty.
    content = PdfReader(local).pages[0].get_contents()
    assert not bool(content) and content.get_data()
    items = [
        rectangle(0, 0, 120, 80, "FFFFFF", layer=-1),
        {"type": "math_localasset", "path": local, "bbox": [20, 30, 100, 70], "layer": 0},
        rectangle(90, 30, 100, 70, "FF0000", layer=1),
    ]
    pdf = emit_native_pdf([{"width": 120, "height": 80, "items": items}], {}, tmp_path / "form.pdf")
    reader = PdfReader(pdf)
    form = next(iter(reader.pages[0]["/Resources"]["/XObject"].values())).get_object()
    assert form["/Subtype"] == "/Form" and len(form.get_data()) > 50
    assert "/Font" in form["/Resources"]
    assert "LOCAL" in reader.pages[0].extract_text()
    image = raster(pdf, tmp_path / "form", dpi=72)
    assert image.getpixel((95, 50)) == (255, 0, 0)
    assert sum(image.convert("L").crop((20, 30, 90, 65)).histogram()[:180]) > 50


def test_image_orientation_alpha_and_local_nonuniform_stroke(fonts, tmp_path):
    asset = Image.new("RGBA", (10, 10), (255, 0, 0, 0))
    for x in range(10):
        for y in range(5):
            asset.putpixel((x, y), (255, 0, 0, 255))
    path = tmp_path / "image.png"
    asset.save(path)
    line = {
        "type": "path",
        "commands": [["M", 5, 15], ["L", 25, 15]],
        "stroke": "000000",
        "width": 2,
        "transform": [2, 0, 0, 3, 10, 10],
    }
    items = [
        rectangle(0, 0, 100, 100, "0000FF", layer=-1),
        {"type": "image", "path": str(path), "bbox": [10, 10, 30, 30]},
        line,
    ]
    pdf = emit_native_pdf(
        [{"width": 100, "height": 100, "items": items}], {}, tmp_path / "image.pdf"
    )
    image = raster(pdf, tmp_path / "image", dpi=72)
    assert image.getpixel((20, 14)) == (255, 0, 0)
    assert image.getpixel((20, 26)) == (0, 0, 255)
    data = PdfReader(pdf).pages[0].get_contents().get_data()
    assert b"2 0 0 3 10 10 cm" in data and b"2 w" in data
    assert image.getpixel((40, 53)) == (0, 0, 0)
    assert image.getpixel((40, 57)) == (0, 0, 0)


def test_unsupported_empty_cluster_and_missing_glyph_fail(fonts, tmp_path):
    item = glyph_item("A", fonts["latin-serif"], 10, 10, 30)
    item["glyphs"][0]["unicode"] = ""
    with pytest.raises(NativePDFError, match="Multi-glyph"):
        emit_native_pdf(
            [{"width": 100, "height": 100, "items": [item]}], fonts, tmp_path / "bad.pdf"
        )
    item["glyphs"][0].update(unicode="A", glyph_id=0)
    with pytest.raises(NativePDFError, match="glyph ID"):
        emit_native_pdf(
            [{"width": 100, "height": 100, "items": [item]}], fonts, tmp_path / "bad.pdf"
        )
