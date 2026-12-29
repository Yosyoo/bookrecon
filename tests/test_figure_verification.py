"""Synthetic Typst-compiled PDF tests for vector figure Form XObject verification."""

from __future__ import annotations

import shutil
from pathlib import Path

import typst
from pypdf import PdfReader

from bookrecon.harness.figure_verify import (
    collect_expected_figures,
    verify_pdf_vector_figures,
)
from bookrecon.harness.hierarchical_vlm import (
    RelationalPageTelemetry,
    _prefer_candidate_with_reason,
    _verify_page_structural,
)
from bookrecon.quality import assess_report


def _compile_typst_pdf(work_dir: Path, name: str, source: str) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    typ_path = work_dir / f"{name}.typ"
    pdf_path = work_dir / f"{name}.pdf"
    typ_path.write_text(source, encoding="utf-8")
    pdf_bytes = typst.compile(str(typ_path))
    pdf_path.write_bytes(pdf_bytes)
    return pdf_path


def _make_vector_asset(assets_dir: Path, stem: str, shape_typst: str) -> Path:
    src = f"#set page(width: 80pt, height: 60pt, margin: 4pt)\n{shape_typst}\n"
    return _compile_typst_pdf(assets_dir, stem, src)


def test_figure_verify_success_and_bbox(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    _make_vector_asset(assets, "fig_a", "#rect(width: 60pt, height: 40pt, stroke: 1pt + black)")
    body = (
        "#set page(width: 240pt, height: 320pt, margin: 24pt)\n"
        "Figure verification sample.\n"
        '#image("assets/fig_a.pdf", width: 80pt)\n'
    )
    pdf_path = _compile_typst_pdf(tmp_path, "page_ok", body)

    tel = _verify_page_structural(
        pdf_path,
        1,
        "",
        ["Figure verification sample."],
        [],
        ["assets/fig_a.pdf"],
        body,
        1,
        0,
        0,
    )
    assert tel.figure_recall == 1.0
    assert tel.missing_figures == []
    assert tel.unverified_figures == []
    assert len(tel.figure_verifications) == 1
    chk = tel.figure_verifications[0]
    assert chk.asset_id == "assets/fig_a.pdf"
    assert chk.status == "verified"
    assert chk.output_page == 1
    assert chk.bbox_bp is not None
    x0, y0, x1, y1 = chk.bbox_bp
    assert 0.0 <= x0 < x1 <= 240.0
    assert 0.0 <= y0 < y1 <= 320.0
    assert 75.0 <= (x1 - x0) <= 85.0

    tel.visual_verified = True
    report = {
        "pages": 1,
        "total_image_xobjects": 0,
        "page_telemetry": [tel.model_dump()],
    }
    qa = assess_report(report)
    assert qa["state"] == "review"
    assert qa["diagnostic"] == {}
    assert "分项未通过或缺证据" in str(qa["review"])


def test_figure_verify_commented_and_disabled_branch(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    _make_vector_asset(assets, "fig_a", "#rect(width: 60pt, height: 40pt, stroke: 1pt + black)")
    body = (
        "#set page(width: 240pt, height: 320pt, margin: 24pt)\n"
        "Body text only.\n"
        '// #image("assets/fig_a.pdf", width: 80pt)\n'
        '#if false { image("assets/fig_a.pdf", width: 80pt) }\n'
    )
    pdf_path = _compile_typst_pdf(tmp_path, "page_commented", body)

    tel = _verify_page_structural(
        pdf_path,
        1,
        "",
        ["Body text only."],
        [],
        ["assets/fig_a.pdf"],
        body,
        1,
        0,
        0,
    )
    assert tel.figure_recall == 0.0
    assert tel.missing_figures == ["assets/fig_a.pdf"]
    assert tel.unverified_figures == []
    assert tel.figure_verifications[0].status == "missing"

    qa = assess_report(
        {"pages": 1, "total_image_xobjects": 0, "page_telemetry": [tel.model_dump()]}
    )
    assert qa["state"] == "diagnostic"
    assert "插图缺失" in qa["diagnostic"]["1"]


def test_figure_verify_wrong_figure(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    _make_vector_asset(assets, "fig_a", "#rect(width: 60pt, height: 40pt, stroke: 1pt + black)")
    _make_vector_asset(assets, "fig_b", "#circle(radius: 20pt, stroke: 1.5pt + black)")
    body = (
        "#set page(width: 240pt, height: 320pt, margin: 24pt)\n"
        '#image("assets/fig_b.pdf", width: 80pt)\n'
    )
    pdf_path = _compile_typst_pdf(tmp_path, "page_wrong", body)

    summary = verify_pdf_vector_figures(pdf_path, ["assets/fig_a.pdf"], body)
    assert summary.figure_recall == 0.0
    assert summary.missing_figures == ["assets/fig_a.pdf"]
    assert summary.checks[0].status == "missing"


def test_figure_verify_same_content_insufficient_reuse(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    fig_a = _make_vector_asset(
        assets, "fig_a", "#rect(width: 50pt, height: 30pt, stroke: 1pt + black)"
    )
    shutil.copy2(fig_a, assets / "fig_a_dup.pdf")

    body_one = (
        "#set page(width: 240pt, height: 320pt, margin: 24pt)\n"
        '#image("assets/fig_a.pdf", width: 70pt)\n'
    )
    pdf_one = _compile_typst_pdf(tmp_path, "page_one_copy", body_one)
    sum_one = verify_pdf_vector_figures(
        pdf_one, ["assets/fig_a.pdf", "assets/fig_a_dup.pdf"], body_one
    )
    assert sum_one.figure_recall == 0.5
    assert sum_one.missing_figures == ["assets/fig_a_dup.pdf"]
    assert [c.status for c in sum_one.checks] == ["verified", "missing"]

    body_two = (
        "#set page(width: 240pt, height: 320pt, margin: 24pt)\n"
        '#image("assets/fig_a.pdf", width: 70pt)\n'
        '#image("assets/fig_a_dup.pdf", width: 70pt)\n'
    )
    pdf_two = _compile_typst_pdf(tmp_path, "page_two_copies", body_two)
    sum_two = verify_pdf_vector_figures(
        pdf_two, ["assets/fig_a.pdf", "assets/fig_a_dup.pdf"], body_two
    )
    assert sum_two.figure_recall == 1.0
    assert sum_two.missing_figures == []
    assert [c.status for c in sum_two.checks] == ["verified", "verified"]


def test_figure_verify_off_page(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    _make_vector_asset(assets, "fig_a", "#rect(width: 50pt, height: 30pt, stroke: 1pt + black)")
    body = (
        "#set page(width: 200pt, height: 200pt, margin: 12pt)\n"
        '#place(top + left, dx: 400pt, dy: 400pt, image("assets/fig_a.pdf", width: 80pt))\n'
    )
    pdf_path = _compile_typst_pdf(tmp_path, "page_off", body)

    summary = verify_pdf_vector_figures(pdf_path, ["assets/fig_a.pdf"], body)
    assert summary.figure_recall == 0.0
    assert summary.missing_figures == ["assets/fig_a.pdf"]
    assert summary.unverified_figures == []
    assert summary.checks[0].status == "off_page"
    assert summary.checks[0].bbox_bp is not None
    assert summary.checks[0].bbox_bp[0] > 200.0


def test_figure_verify_tiny_scaled_unverified(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    _make_vector_asset(assets, "fig_a", "#rect(width: 60pt, height: 40pt, stroke: 1pt + black)")
    body = (
        "#set page(width: 240pt, height: 320pt, margin: 24pt)\n"
        "Tiny scaled figure.\n"
        '#image("assets/fig_a.pdf", width: 0.1pt)\n'
    )
    pdf_path = _compile_typst_pdf(tmp_path, "page_tiny", body)

    summary = verify_pdf_vector_figures(pdf_path, ["assets/fig_a.pdf"], body)
    assert summary.figure_recall == 1.0
    assert summary.missing_figures == []
    assert summary.unverified_figures == ["assets/fig_a.pdf"]
    assert summary.checks[0].status == "unverified"
    assert summary.checks[0].output_page == 1
    assert summary.checks[0].reason == "tiny_visible_extent"


def test_figure_verify_partially_off_page_unverified(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    _make_vector_asset(assets, "fig_a", "#rect(width: 60pt, height: 40pt, stroke: 1pt + black)")
    body = (
        "#set page(width: 200pt, height: 200pt, margin: 0pt)\n"
        '#place(top + left, dx: 180pt, dy: 40pt, image("assets/fig_a.pdf", width: 80pt))\n'
    )
    pdf_path = _compile_typst_pdf(tmp_path, "page_clipped", body)

    summary = verify_pdf_vector_figures(pdf_path, ["assets/fig_a.pdf"], body)
    assert summary.figure_recall == 1.0
    assert summary.missing_figures == []
    assert summary.unverified_figures == ["assets/fig_a.pdf"]
    assert summary.checks[0].status == "unverified"
    assert summary.checks[0].output_page == 1
    assert summary.checks[0].reason == "clipped_by_page_boundary"


def test_figure_verify_missing_file_unsafe_path_and_catalog(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    # Create an out-of-bounds PDF outside assets/ to confirm traversal is rejected.
    _make_vector_asset(tmp_path, "escape", "#rect(width: 50pt, height: 30pt, stroke: 1pt + black)")
    body = "#set page(width: 200pt, height: 200pt, margin: 12pt)\nPlain text.\n"
    pdf_path = _compile_typst_pdf(tmp_path, "page_missing_files", body)

    prog_page = {
        "nontext_blocks": [
            {
                "kind": "vector_diagram",
                "asset_path": "assets/missing_diag.pdf",
                "bbox_bp": [10.0, 10.0, 90.0, 90.0],
            },
            {
                "kind": "vector_diagram",
                "asset_path": None,
                "bbox_bp": [10.0, 100.0, 90.0, 160.0],
            },
            {
                "kind": "table",
                "bbox_bp": [10.0, 170.0, 180.0, 195.0],
            },
        ]
    }
    expected = collect_expected_figures(prog_page, assets)
    assert len(expected) == 2
    assert expected[0] == "assets/missing_diag.pdf"

    summary = verify_pdf_vector_figures(pdf_path, [*expected, "../escape.pdf"], body)
    assert summary.figure_recall == 0.0
    assert len(summary.missing_figures) == 3
    assert [c.status for c in summary.checks] == [
        "missing_asset",
        "missing_asset",
        "unsafe_path",
    ]
    assert summary.checks[2].asset_id.startswith("unsafe:")


def test_figure_verify_multipage_ranges(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    _make_vector_asset(assets, "fig_a", "#rect(width: 60pt, height: 40pt, stroke: 1pt + black)")
    _make_vector_asset(assets, "fig_b", "#circle(radius: 20pt, stroke: 1.5pt + black)")
    body = (
        "#set page(width: 240pt, height: 320pt, margin: 24pt)\n"
        'Page 1\n#image("assets/fig_a.pdf", width: 80pt)\n'
        "#pagebreak()\n"
        'Page 2\n#image("assets/fig_b.pdf", width: 80pt)\n'
    )
    pdf_path = _compile_typst_pdf(tmp_path, "book_two_pages", body)
    reader = PdfReader(str(pdf_path))
    cache: dict[Path, tuple[str | None, str | None]] = {}

    p1_ok = verify_pdf_vector_figures(
        pdf_path, ["assets/fig_a.pdf"], body, page_indices=[0], reader=reader, asset_sha_cache=cache
    )
    assert p1_ok.figure_recall == 1.0
    assert p1_ok.checks[0].output_page == 1

    p1_wrong = verify_pdf_vector_figures(
        pdf_path, ["assets/fig_b.pdf"], body, page_indices=[0], reader=reader, asset_sha_cache=cache
    )
    assert p1_wrong.figure_recall == 0.0
    assert p1_wrong.missing_figures == ["assets/fig_b.pdf"]

    p2_ok = verify_pdf_vector_figures(
        pdf_path, ["assets/fig_b.pdf"], body, page_indices=[1], reader=reader, asset_sha_cache=cache
    )
    assert p2_ok.figure_recall == 1.0
    assert p2_ok.checks[0].output_page == 2

    span_ok = verify_pdf_vector_figures(
        pdf_path,
        ["assets/fig_a.pdf", "assets/fig_b.pdf"],
        body,
        page_indices=[0, 1],
        reader=reader,
        asset_sha_cache=cache,
    )
    assert span_ok.figure_recall == 1.0
    assert [c.output_page for c in span_ok.checks] == [1, 2]


def test_figure_verify_unverified_review_and_candidate_guard(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    _make_vector_asset(assets, "fig_a", "#rect(width: 60pt, height: 40pt, stroke: 1pt + black)")
    body_rot = (
        "#set page(width: 240pt, height: 320pt, margin: 24pt)\n"
        '#rotate(30deg, image("assets/fig_a.pdf", width: 80pt))\n'
    )
    pdf_rot = _compile_typst_pdf(tmp_path, "page_rotated", body_rot)

    tel_unv = _verify_page_structural(
        pdf_rot,
        1,
        "",
        [],
        [],
        ["assets/fig_a.pdf"],
        body_rot,
        1,
        0,
        0,
    )
    assert tel_unv.missing_figures == []
    assert tel_unv.figure_recall == 1.0
    assert tel_unv.unverified_figures == ["assets/fig_a.pdf"]
    assert tel_unv.figure_verifications[0].status == "unverified"

    tel_unv.visual_verified = True
    qa = assess_report(
        {"pages": 1, "total_image_xobjects": 0, "page_telemetry": [tel_unv.model_dump()]}
    )
    assert qa["state"] == "review"
    assert qa["diagnostic"] == {}
    assert "插图待核" in qa["review"]["1"]

    verified_tel = RelationalPageTelemetry(
        page_number=1,
        compiled=True,
        page_count=1,
        cjk_recall=1.0,
        bigram_recall=1.0,
        figure_recall=1.0,
        missing_figures=[],
        unverified_figures=[],
    )
    unverified_tel = verified_tel.model_copy(
        update={"unverified_figures": ["assets/fig_a.pdf"]}
    )
    sel_down, reason_down = _prefer_candidate_with_reason(unverified_tel, verified_tel)
    assert sel_down is False
    assert reason_down == "content_regressed"

    sel_up, reason_up = _prefer_candidate_with_reason(verified_tel, unverified_tel)
    assert sel_up is True
    assert reason_up == "structural_score_improved"


def test_figure_verify_no_false_positive_and_legacy_report(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "logo.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20" viewBox="0 0 40 20">'
        '<rect x="2" y="2" width="36" height="16" fill="none" stroke="black" stroke-width="2"/>'
        "</svg>",
        encoding="utf-8",
    )
    body = (
        "#set page(width: 240pt, height: 320pt, margin: 24pt)\n"
        "Formula $x^2 + y^2 = z^2$ and table:\n"
        "#table(columns: 2, [A], [B], [1], [2])\n"
        '#image("assets/logo.svg", width: 40pt)\n'
    )
    pdf_path = _compile_typst_pdf(tmp_path, "page_formula_table_svg", body)

    tel_none = _verify_page_structural(
        pdf_path, 1, "", [], [], [], body, 1, 0, 0, expected_tables=1
    )
    assert tel_none.figure_recall == 1.0
    assert tel_none.missing_figures == []
    assert tel_none.unverified_figures == []
    assert tel_none.figure_verifications == []

    svg_summary = verify_pdf_vector_figures(pdf_path, ["assets/logo.svg"], body)
    assert svg_summary.figure_recall == 1.0
    assert svg_summary.missing_figures == []
    assert svg_summary.checks[0].status == "verified"

    legacy_report = {
        "pages": 1,
        "total_image_xobjects": 0,
        "page_telemetry": [
            {
                "page_number": 1,
                "compiled": True,
                "compiled_via_fallback": False,
                "visual_verified": True,
                "page_count": 1,
                "image_xobjects": 0,
                "char_overlap_collisions": 0,
                "cjk_recall": 1.0,
                "bigram_recall": 1.0,
                "num_token_recall": 1.0,
                "formula_recall": 1.0,
                "figure_recall": 1.0,
                "missing_figures": [],
            }
        ],
    }
    qa = assess_report(legacy_report)
    assert qa["state"] == "review"
    assert qa["diagnostic"] == {}
    assert "分项未通过或缺证据" in str(qa["review"])
