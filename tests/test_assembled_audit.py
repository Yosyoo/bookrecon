"""Synthetic checks on independent multi-output audit. No model calls or scan replay."""

import itertools
import runpy
from pathlib import Path

import numpy as np
import pytest
import typst
from PIL import Image

from bookrecon.util import file_hash, write_json

audit_module = runpy.run_path(str(Path(__file__).parents[1] / "scripts/audits/assembled.py"))
audit = audit_module["audit"]
alignment = audit_module["_alignment"]
ranges = audit_module["_ranges"]


@pytest.mark.parametrize(("dy", "dx"), [(0, 0), (-8, 16), (8, -4)])
def test_projection_separates_page_scale_and_ink_displacement(dy, dx):
    compare = audit_module["_ink_projection"]
    a = np.full((64, 128), 255, dtype=np.uint8)
    assert compare(a, a) is None
    a[16:40, 32:80] = 55
    b = np.roll(a, (dy, dx), (0, 1))
    b[b == 55] = 155
    stats = compare(a, np.repeat(np.repeat(b, 2, axis=0), 2, axis=1))
    assert stats["mean_darkness_ratio"] == pytest.approx(0.5)
    for axis, shift in (("x", dx / 128), ("y", dy / 64)):
        assert stats[axis + "_w1"] == pytest.approx(abs(shift))
        assert stats[axis + "_centroid_shift"] == pytest.approx(shift)


@pytest.mark.parametrize("source,render", [
    ("apple honey", "honey apple"), ("甲乙甲丙丁", "丁甲丙甲"), ("abcdef", ""),
    ("123123", "222331"), ("aaa", "aaaaaa"),
])
def test_ordered_recall_matches_exhaustive_subsequences(source, render):
    result = alignment(source, render, render)
    reference = source.replace(" ", "")
    actual = render.replace(" ", "")

    def exists(subsequence):
        iterator = iter(actual)
        return all(char in iterator for char in subsequence)

    length = max(n for n in range(len(reference) + 1)
                 if any(exists(seq) for seq in itertools.combinations(reference, n)))
    assert result["ordered_recall"] == length / len(reference)
    assert result["ordered_recall"] <= result["unordered_recall"]
    assert alignment("", render, render) is None


@pytest.mark.parametrize("second,count", [(1, 1), (2, 1), (3, 0), (3, 2), (4, 1)])
def test_output_overlap_gap_or_unreported_pages_rejected(second, count):
    pages = [{"page_number": 2}, {"page_number": 4}]
    telemetry = [dict(pages[0], output_page_start=1, page_count=2),
                 dict(pages[1], output_page_start=second, page_count=count)]
    with pytest.raises(ValueError, match="output|Output"):
        ranges(pages, telemetry, 4, 3)


def test_audit_real_assembled_spill_and_source_layer(tmp_path):
    folder = tmp_path / "hierarchy_typst"
    folder.mkdir()
    output = tmp_path / "audit"
    source, target = tmp_path / "source.pdf", folder / "book.pdf"
    page = b"#set page(width: 144pt, height: 96pt, margin: 8pt)\n"
    source.write_bytes(typst.compile(page + b"Apple Honey #pagebreak() Nectar"))
    target.write_bytes(typst.compile(page + b"Apple #pagebreak() Honey #pagebreak() Nectar"))
    write_json(tmp_path / "summary.json", {
        "source_pdf": str(source), "deliverables": {"book_pdf_sha256": file_hash(target)},
    })
    write_json(tmp_path / "book.program.json", {
        "source_sha256": file_hash(source),
        "content": {"pages": [
            {"page_number": 1, "lines": [{"ocr_raw_text": "Honey Apple"}]},
            {"page_number": 2},
        ]},
    })
    write_json(folder / "hierarchy_report.json", {"page_telemetry": [
        {"page_number": 1, "output_page_start": 1, "page_count": 2},
        {"page_number": 2, "output_page_start": 3, "page_count": 1},
    ]})
    first, second = audit(tmp_path, output, dpi=72)["details"]
    assert [out["spill"] for out in first["outputs"]] == [False, True]
    assert first["first_output_layout"]["overflow_comparable_only"]
    assert first["ocr"]["unordered_recall"] == 1
    assert first["ocr"]["ordered_recall"] < 1
    assert first["source_text_layer"]["ordered_recall"] == 1
    assert second["source_text_layer"]["ordered_recall"] == 1
    assert second["ocr"] is second["figures"] is second["formula_slots"] is None
    assert (output / "assembled.json").is_file()
    for out in first["outputs"] + second["outputs"]:
        with Image.open(output / out["compare"]) as png:
            assert png.size == (296, 96)
    with pytest.raises(FileExistsError):
        audit(tmp_path, output)
    with pytest.raises(ValueError, match="Assembled PDF hash mismatch"):
        audit(tmp_path, tmp_path / "corrupt", pdf=source)


def test_figure_offset_abstains_for_repeated_identical_assets_and_spill(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    Image.new("RGB", (8, 8), "#285078").save(assets / "unit.png")
    image = '#image("assets/unit.png", width: 16pt, height: 16pt)'
    doc = tmp_path / "test.typ"
    doc.write_text(f'#set page(width: 100pt, height: 120pt, margin: 10pt)\n'
                   f'#pagebreak(weak: false)\n{image}\n#pagebreak()\n{image}')
    pdf = tmp_path / "output.pdf"
    pdf.write_bytes(typst.compile(str(doc)))
    figures = audit_module["_figures"]
    block = {"asset_path": "unit.png", "kind": "photo", "bbox_bp": [12, 7, 28, 23]}
    assert figures([block], range(1, 2), pdf)[0]["bbox_delta_bp"] == [-2, 3, -2, 3]
    assert figures([block], range(2), pdf)[0]["bbox_delta_bp"] is None
    assert all(f["bbox_delta_bp"] is None for f in figures([block, block], range(1, 3), pdf))


def test_interruption_requires_compiler_digest_and_complete_source_maps(tmp_path):
    folder = tmp_path / "hierarchy_typst"
    folder.mkdir()
    source, pdf = tmp_path / "source.pdf", folder / "book.pdf"
    source.write_bytes(typst.compile(b"Visible text"))
    pdf.write_bytes(typst.compile(b"Visible #pagebreak() text"))
    write_json(tmp_path / "book.program.json", {
        "source_sha256": file_hash(source),
        "content": {"pages": [{"page_number": 1, "width_bp": 595, "height_bp": 842, "lines": []}]},
    })
    out = tmp_path / "inspection"
    with pytest.raises(ValueError, match="digest"):
        audit(tmp_path, out, source=source)
    write_json(folder / "typst-compile-verification.json", {"pdf_sha256": file_hash(pdf), "page_count": 2})
    with pytest.raises(ValueError, match="output map"):
        audit(tmp_path, out, source=source)
    write_json(folder / "source-p0001.json", {"page_number": 1, "output_start": 1, "output_count": 2})
    with pytest.raises(ValueError, match="hash mismatch"):
        audit(tmp_path, out, source=source, pdf=source)
    result = audit(tmp_path, out, source=source, dpi=72)
    assert result["range_source"] == "interrupted_source_maps" and result["reported_quality"] is None
    assert result["details"][0]["reported"]["visual_verified"] is None
    assert len(result["details"][0]["outputs"]) == 2
    assert not (tmp_path / "quality.json").exists() and not (tmp_path / "book.pdf").exists()


def test_style_comparison_uses_same_source_letters_and_abstains():
    module = runpy.run_path(str(Path(__file__).parents[1] / "scripts/audits/paired_typography.py"))
    compare = module["compare_styles"]
    style = module["_style"]
    regular, bold, italic = style("CMR10"), style("AAA+Family-Bold"), style("CMTI10")
    assert regular == (False, False) and bold == (True, False) and italic == (False, True)
    assert style("unclassified") is None and style("FamilyMath-Regular") is None
    source = [(char, regular) for char in "abcdefgh"]
    before = [(char, bold) for char, _ in source]
    after = [(char, italic) for char, _ in source[:5]]
    r = compare(source, before, after)
    assert (r["matched_before"], r["matched_after"], r["common"]) == (8, 5, 5)
    assert r["bold"]["before"]["mismatches"] == r["italic"]["after"]["mismatches"] == 5
    assert compare(source, after, before)["italic"]["before"] == r["italic"]["after"]
    assert compare(source, before, after[:3])["bold"] is None


@pytest.mark.parametrize("scale", [0.5, 1, 3])
def test_latin_breaks_require_unique_adjacent_prose_across_scales(scale):
    measure = audit_module["_latin_breaks"]
    first, second = "The sky above", "the open water"
    lines = [
        {"text": text, "style_id": "body", "layout_block_id": 4,
             "source_bbox_bp": [scale*x for x in (10, y, 200, y+12)]}
        for y, text in [(10, first), (26, second)]
    ]
    page = {"lines": lines}
    assert measure(page, lines)["error_rate"] == 0
    moved = measure(page, [{"text": first+" the"}, {"text": "open water"}])
    assert moved == {"eligible": 1, "matched": 1, "preserved": 0, "error_rate": 1}
    for output in ([], lines * 2):
        assert measure(page, output)["error_rate"] == 1
        assert measure(page, output)["matched"] == 0
    assert measure({"lines": lines * 2}, lines)["error_rate"] is None
    for change in ({"layout_block_id": 5}, {"style_id": "header"},
                   {"text": "123 * 456"}, {"layout_label": "display_formula"}):
        other = {"lines": [lines[0], dict(lines[1], **change)]}
        assert measure(other, lines)["eligible"] == 0
