"""Comprehensive unit & integration tests for the V17.0–V17.4 architecture."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pdfplumber
import pytest

from bookrecon.design import (
    PageTemplate,
    build_design_spec_from_discovery,
)
from bookrecon.discovery import (
    PageLayoutFeatures,
    cluster_book_pages,
    extract_page_layout_features,
    match_page_to_clusters,
)
from bookrecon.evidence import (
    BookEvidenceStore,
    EvidenceValue,
    FailureRecord,
    PageEvidence,
)
from bookrecon.harness.hierarchical_vlm import (
    BookHierarchySpec,
    RelationalPageTelemetry,
    _prefer_candidate_with_reason,
    compile_book_theme_typst,
)
from bookrecon.harness.page_plan import Figure, PagePlan, unwrap_plan_response
from bookrecon.ir import (
    AnchoredGroupNode,
    BlankPageNode,
    CodeBlockNode,
    FigureGroupNode,
    GridGroupNode,
    HeadingNode,
    PageIR,
    ParagraphNode,
    SpatialConstraint,
    TOCEntryNode,
    page_plan_to_ir,
)
from bookrecon.program import BookProgram, BookSpecV2, GridSpec, LeadingRule, SizeCode, StyleV2
from bookrecon.solver import (
    SolverParameterBounds,
    TypesetCandidateEval,
    TypographyParams,
    measure_pdf_overflow_pt,
    solve_page_typography_fit,
    solve_toc_or_grid_layout,
    solve_vertical_budget,
)
from bookrecon.spec.template import BookTemplate
from bookrecon.typst_engine.compiler import compile_book_typst
from bookrecon.typst_engine.ir_compiler import compile_page_ir
from bookrecon.typst_engine.palette import build_typst_palette
from bookrecon.verification import (
    CharAlignmentPair,
    analyze_char_error_signatures,
    attribute_book_errors,
    attribute_page_errors,
    measure_line_char_boxes,
)


def _minimal_theme(work_dir: Path, *, page_w: float = 420.0, page_h: float = 595.0) -> tuple[str, BookTemplate]:
    work_dir.mkdir(parents=True, exist_ok=True)
    spec = BookHierarchySpec()
    tpl = BookTemplate(
        trim_width_bp=page_w,
        trim_height_bp=page_h,
        body_font_path="",
        latin_font_path="",
        math_font_path="",
        body_size_pt=10.5,
        heading_size_pt=14.0,
        body_leading_pt=16.5,
        margin_inner_bp=50.0,
        margin_outer_bp=50.0,
        margin_top_bp=55.0,
        margin_bottom_bp=55.0,
    )
    size = SizeCode(name="五号", size_pt=10.5)
    prog = BookProgram(
        source_sha256="0" * 64,
        spec=BookSpecV2(
            scale_pt_per_px=0.5,
            estimated_dpi=144.0,
            grid=GridSpec(
                n_chars=30,
                m_lines=28,
                leading_rule=LeadingRule(name="16.5pt", leading_pt=16.5),
            ),
            styles={"body": StyleV2(role="body", size=size, tracking_em=0.0)},
        ),
        content={"pages": [{"page_number": 1, "width_bp": page_w, "height_bp": page_h, "lines": []}]},
    )
    palette = build_typst_palette(tpl)
    theme_typ = compile_book_theme_typst(spec, palette, tpl, prog, use_mitex=False)
    (work_dir / "book_theme.typ").write_text(theme_typ, encoding="utf-8")
    return theme_typ, tpl


def _compile_body(work_dir: Path, body: str, *, page_w: float = 420.0, page_h: float = 595.0) -> Path:
    _, tpl = _minimal_theme(work_dir, page_w=page_w, page_h=page_h)
    doc = (
        '#import "book_theme.typ": *\n'
        f"#set page(width: {page_w:.2f}pt, height: {page_h:.2f}pt, "
        "margin: (left: 50pt, right: 50pt, top: 55pt, bottom: 55pt))\n"
        f"{body}\n"
    )
    palette = build_typst_palette(tpl)
    res = compile_book_typst(doc, palette, work_dir, ppi=72.0, typ_name="test_page.typ")
    return Path(res.pdf_path)


# ---------------------------------------------------------------------------
# V17.0: Unified Evidence & BookEvidenceStore
# ---------------------------------------------------------------------------


def test_evidence_value_uncertainty_and_locking():
    weak = EvidenceValue(value=400.0, unit="pt", source="single_page", confidence=0.55, support_count=1)
    assert not weak.should_lock()
    lo, hi = weak.allowable_range()  # type: ignore[misc]
    assert lo < 400.0 < hi
    assert weak.clamp(500.0) == hi

    strong = EvidenceValue(
        value=405.0, unit="pt", source="multi_page_consensus", confidence=0.92, support_count=12, locked=True
    )
    assert strong.should_lock()
    assert strong.allowable_range() == (405.0, 405.0)


def test_evidence_store_reuse_policy_and_invalidation(tmp_path: Path):
    store = BookEvidenceStore(tmp_path / "proj", source_pdf="dummy.pdf", source_sha256="abc123", total_pages=10)
    pe = PageEvidence(page_number=2, width_bp=420.0, height_bp=595.0, ink_ratio=0.08, ocr_line_count=25)
    store.save_page_evidence(pe, module_version="1.0")
    loaded = store.load_page_evidence(2, expected_version="1.0", experiment_mode="real_e2e")
    assert loaded is not None and loaded.ocr_line_count == 25
    # Version mismatch causes clean miss
    assert store.load_page_evidence(2, expected_version="2.0") is None

    # Strict reuse policy: manual & historical artifacts NEVER loaded in real_e2e
    store.save_json_artifact("manual_structure", {"blocks": ["manual"]}, module_version="1.0", subkey="p1")
    store.save_json_artifact("historical_vlm_plan", {"blocks": ["old"]}, module_version="1.0", subkey="p1")
    assert store.load_json_artifact("manual_structure", experiment_mode="real_e2e", subkey="p1") is None
    assert store.load_json_artifact("historical_vlm_plan", experiment_mode="real_e2e", subkey="p1") is None
    assert store.load_json_artifact("manual_structure", experiment_mode="manual_structure_replay", subkey="p1") is not None
    assert store.load_json_artifact("historical_vlm_plan", experiment_mode="historical_replay", subkey="p1") is not None

    # Selective invalidation clears only target module
    removed = store.invalidate_module("page_evidence")
    assert any("p0002.json" in r for r in removed)
    assert store.load_page_evidence(2, expected_version="1.0") is None

    # Source SHA-256 mismatch is rejected
    with pytest.raises(ValueError, match="source_sha256 mismatch"):
        BookEvidenceStore(tmp_path / "proj", source_sha256="different_sha")

    # Failure taxonomy persistence
    fp = store.save_failures(
        [
            FailureRecord(
                page_number=4, stage="compose", scope="page", category="overflow", code="p2_spill", blocking=True
            ),
            FailureRecord(
                page_number=5,
                stage="compose",
                scope="page",
                category="diagnostic_fallback",
                code="ocr_fallback",
                blocking=True,
                is_diagnostic_fallback=True,
            ),
        ]
    )
    assert fp.is_file()


# ---------------------------------------------------------------------------
# V17.1: Unsupervised Page-Type Discovery & Three-Tier BookDesignSpec
# ---------------------------------------------------------------------------


def _synth_scan_blank(h: int = 420, w: int = 300) -> np.ndarray:
    return np.full((h, w), 252, dtype=np.uint8)


def _synth_scan_body(h: int = 420, w: int = 300, *, is_odd: bool = True) -> np.ndarray:
    img = np.full((h, w), 252, dtype=np.uint8)
    ml = 42 if is_odd else 28
    mr = 28 if is_odd else 42
    # Running header + rule
    cv2.rectangle(img, (ml, 24), (w - mr, 31), 30, -1)
    cv2.line(img, (ml, 36), (w - mr, 36), 40, 1)
    # 22 uniform full-width body lines
    for i in range(22):
        y = 52 + i * 15
        x0 = ml + (18 if i % 6 == 0 else 0)
        x1 = (w - mr - 55) if (i % 6 == 5) else (w - mr)
        cv2.rectangle(img, (x0, y), (x1, y + 7), 25, -1)
    return img


def _synth_scan_title(h: int = 420, w: int = 300) -> np.ndarray:
    img = np.full((h, w), 252, dtype=np.uint8)
    # Top series line
    cv2.rectangle(img, (95, 45), (205, 53), 25, -1)
    # Centered title + author
    cv2.rectangle(img, (75, 165), (225, 181), 20, -1)
    cv2.rectangle(img, (115, 198), (185, 206), 30, -1)
    # Bottom publisher group
    cv2.rectangle(img, (100, 355), (200, 364), 30, -1)
    return img


def _synth_scan_toc(h: int = 420, w: int = 300) -> np.ndarray:
    img = np.full((h, w), 252, dtype=np.uint8)
    ml, mr = 35, 35
    for i in range(18):
        y = 55 + i * 17
        indent = 0 if i % 4 == 0 else 18
        cv2.rectangle(img, (ml + indent, y), (ml + indent + 70, y + 6), 25, -1)
        # Dotted leader
        for dx in range(ml + indent + 78, w - mr - 20, 6):
            cv2.rectangle(img, (dx, y + 3), (dx + 2, y + 5), 40, -1)
        # Right-aligned folio digits
        cv2.rectangle(img, (w - mr - 14, y), (w - mr, y + 6), 25, -1)
    return img


def test_unsupervised_discovery_clusters_archetypes_and_detects_unknown():
    feats: list[PageLayoutFeatures] = []
    # Blank page
    feats.append(extract_page_layout_features(_synth_scan_blank(), page_number=1, width_bp=420, height_bp=595))
    # 3 title-like sparse pages
    for p in (2, 3, 4):
        feats.append(extract_page_layout_features(_synth_scan_title(), page_number=p, width_bp=420, height_bp=595))
    # 4 TOC pages
    for p in (5, 6, 7, 8):
        feats.append(extract_page_layout_features(_synth_scan_toc(), page_number=p, width_bp=420, height_bp=595))
    # 10 mirrored odd/even body pages
    for p in range(9, 19):
        feats.append(
            extract_page_layout_features(
                _synth_scan_body(is_odd=(p % 2 == 1)), page_number=p, width_bp=420, height_bp=595
            )
        )

    disc = cluster_book_pages(feats, max_clusters=6, min_cluster_size=2, mirror_invariant=True)
    assert disc.pages_analyzed == 18
    assert disc.page_to_cluster[1] == "C_blank"
    # Odd and even body pages must cluster together (mirror invariant)
    body_clusters = {disc.page_to_cluster[p] for p in range(9, 19)}
    assert len(body_clusters) == 1
    # Title pages and TOC pages must be separated from body pages
    body_cid = next(iter(body_clusters))
    assert disc.page_to_cluster[2] != body_cid
    assert disc.page_to_cluster[5] != body_cid

    # Match an in-distribution body page -> high confidence match
    new_body = extract_page_layout_features(_synth_scan_body(is_odd=True), page_number=99, width_bp=420, height_bp=595)
    m_body = match_page_to_clusters(new_body, disc)
    assert not m_body.is_unknown
    assert m_body.matched_cluster_id == body_cid

    # Match an unseen extreme out-of-distribution layout (dense full-page table grid) -> unknown!
    grid_img = np.full((420, 300), 252, dtype=np.uint8)
    for y in range(40, 380, 28):
        cv2.line(grid_img, (20, y), (280, y), 15, 2)
    for x in range(20, 281, 32):
        cv2.line(grid_img, (x, 40), (x, 380), 15, 2)
    unseen = extract_page_layout_features(grid_img, page_number=100, width_bp=420, height_bp=595)
    m_unseen = match_page_to_clusters(unseen, disc)
    assert m_unseen.is_unknown and m_unseen.matched_cluster_id == "unknown"

    # Build 3-tier BookDesignSpec from discovery
    design = build_design_spec_from_discovery(disc, trim_width_pt=420.0, trim_height_pt=595.0)
    assert "T_blank" in design.templates
    assert len(design.templates) >= 3
    assert design.resolve_template(cluster_id=body_cid) is not None
    assert design.resolve_template(cluster_id="unknown") is None

    # Register newly discovered template for unknown page
    new_t = PageTemplate(template_id="T_tbl", semantic_role="tabular", cluster_id="C_tbl", layout_mode="grid")
    design.register_template(new_t)
    assert design.resolve_template(cluster_id="C_tbl") == new_t


# ---------------------------------------------------------------------------
# V17.2: Hierarchical PageIR, Code Blocks, Anchored Title Pages & Blank Pages
# ---------------------------------------------------------------------------


def test_ir_anchored_title_page_places_bottom_publisher_near_bottom(tmp_path: Path):
    ir = PageIR(
        page_number=1,
        semantic_role="title",
        layout_mode="anchored",
        root_nodes=[
            AnchoredGroupNode(
                id="G_top",
                zone="top",
                align="center",
                children=[ParagraphNode(id="P1", text="Computer Science Series")],
            ),
            AnchoredGroupNode(
                id="G_mid",
                zone="center",
                align="center",
                children=[
                    HeadingNode(id="H1", level=1, text="Web Engineering", align="center"),
                    ParagraphNode(id="P2", text="Author Name"),
                ],
            ),
            AnchoredGroupNode(
                id="G_bot",
                zone="bottom",
                align="center",
                children=[ParagraphNode(id="P3", text="University Press 2025")],
            ),
        ],
    )
    body = compile_page_ir(ir, use_mitex=False)
    pdf_path = _compile_body(tmp_path, body)
    with pdfplumber.open(pdf_path) as pdf:
        assert len(pdf.pages) == 1
        words = pdf.pages[0].extract_words()
        top_y = min(w["top"] for w in words if "Series" in w["text"])
        bot_y = max(w["bottom"] for w in words if "Press" in w["text"])
        ph = float(pdf.pages[0].height)
        assert top_y < 0.25 * ph
        assert bot_y > 0.72 * ph


def test_ir_and_page_plan_code_block_immune_to_metacharacters(tmp_path: Path):
    tricky_code = (
        '<div id="app">\n'
        '    <script>const x = `#image("bad") $a + b$ @@ -1,2`;</script>\n'
        "    #include <stdio.h>\n"
        "    @decorator\n"
        "</div>"
    )
    ir = PageIR(
        page_number=17,
        semantic_role="code",
        layout_mode="flow",
        root_nodes=[
            HeadingNode(id="H1", level=2, text="Listing 1"),
            CodeBlockNode(id="C1", code=tricky_code, language="html"),
        ],
    )
    body = compile_page_ir(ir, use_mitex=False)
    pdf_path = _compile_body(tmp_path, body)
    with pdfplumber.open(pdf_path) as pdf:
        assert len(pdf.pages) == 1
        txt = pdf.pages[0].extract_text() or ""
        assert "<div" in txt and "#include" in txt and "@decorator" in txt

    # Also verify via PagePlan `@@code` with fenced body AND raw `@@` inside code
    raw_reply = f"@@page-type code\n@@code\n```html\n{tricky_code}\n```"
    unwrapped = unwrap_plan_response(raw_reply)
    plan = PagePlan.compose(unwrapped, {})
    lifted = page_plan_to_ir(plan, page_number=17)
    assert isinstance(lifted.root_nodes[0], CodeBlockNode)
    pdf_path2 = _compile_body(tmp_path / "plan", plan.compile())
    with pdfplumber.open(pdf_path2) as pdf:
        assert len(pdf.pages) == 1


def test_ir_blank_page_and_toc_and_validation(tmp_path: Path):
    blank_ir = PageIR(
        page_number=4,
        semantic_role="blank",
        layout_mode="blank",
        root_nodes=[BlankPageNode(id="B1")],
    )
    pdf_blank = _compile_body(tmp_path / "blank", compile_page_ir(blank_ir, use_mitex=False))
    with pdfplumber.open(pdf_blank) as pdf:
        assert len(pdf.pages) == 1
        assert (pdf.pages[0].extract_text() or "").strip() == ""

    toc_ir = PageIR(
        page_number=5,
        semantic_role="toc",
        layout_mode="grid",
        root_nodes=[
            GridGroupNode(
                id="G_toc",
                columns=1,
                children=[
                    TOCEntryNode(id="E1", title="Chapter 1 Introduction", page_label="1", level=1, bold=True),
                    TOCEntryNode(id="E2", title="1.1 Overview", page_label="3", level=2, indent_em=1.5),
                ],
            )
        ],
    )
    pdf_toc = _compile_body(tmp_path / "toc", compile_page_ir(toc_ir, use_mitex=False))
    with pdfplumber.open(pdf_toc) as pdf:
        assert len(pdf.pages) == 1
        txt = pdf.pages[0].extract_text() or ""
        assert "Chapter 1" in txt and "Overview" in txt

    # Validation catches duplicate figure references and invalid constraint target
    bad_ir = PageIR(
        page_number=9,
        root_nodes=[
            FigureGroupNode(id="G1", asset_refs=["F1"]),
            FigureGroupNode(
                id="G2",
                asset_refs=["F1"],
                constraints=[SpatialConstraint(type="after", target_id="MISSING")],
            ),
        ],
    )
    errs = bad_ir.validate_tree()
    assert "duplicate_figure_ref:F1" in errs
    assert "unknown_constraint_target:MISSING" in errs


def test_page_plan_blank_and_anchored_roundtrip(tmp_path: Path):
    bp = PagePlan.compose("@@page-type blank\n@@blank\n", {})
    assert bp.compile() == "#blank-page()"
    ap = PagePlan.compose(
        "@@page-type title\n@@anchored-top\nTop Series\n@@anchored-bottom\nBottom Press", {}
    )
    compiled = ap.compile()
    assert "#anchored-page[" in compiled and "#v(1fr)" in compiled
    pdf_path = _compile_body(tmp_path, compiled)
    with pdfplumber.open(pdf_path) as pdf:
        assert len(pdf.pages) == 1


# ---------------------------------------------------------------------------
# V17.3: Solver & Quantified Overflow Measurement
# ---------------------------------------------------------------------------


def test_measure_pdf_overflow_pt_quantifies_spill(tmp_path: Path):
    # 1-page fit
    p1 = _compile_body(tmp_path / "fit", "\n\n".join(f"Paragraph {i} short text." for i in range(8)))
    m1 = measure_pdf_overflow_pt(p1, margin_top_pt=55.0, margin_bottom_pt=55.0)
    assert m1.page_count == 1 and m1.overflow_pt == 0.0

    # Small overflow (~2 paragraphs onto page 2)
    p_small = _compile_body(
        tmp_path / "small",
        "\n\n".join(f"Paragraph {i} with enough words to occupy one clean line." for i in range(25)),
    )
    m_small = measure_pdf_overflow_pt(p_small, margin_top_pt=55.0, margin_bottom_pt=55.0)
    assert m_small.page_count == 2 and 5.0 < m_small.overflow_pt < 120.0

    # Large overflow (~12 paragraphs onto page 2)
    p_big = _compile_body(
        tmp_path / "big",
        "\n\n".join(f"Paragraph {i} with enough words to occupy one clean line." for i in range(36)),
    )
    m_big = measure_pdf_overflow_pt(p_big, margin_top_pt=55.0, margin_bottom_pt=55.0)
    assert m_big.page_count == 2 and m_big.overflow_pt > m_small.overflow_pt + 40.0


def test_vertical_budget_grid_and_typography_fit_solver():
    bounds = SolverParameterBounds(leading_scale=(0.88, 1.06), block_gap_scale=(0.80, 1.20))
    # Slightly over budget (needs ~4% leading reduction -> feasible: 30*10.5 + 30*6 + 15 = 510 > 495 > 485.4)
    sol = solve_vertical_budget(
        available_height_pt=495.0,
        line_count=30,
        linebox_pt=10.5,
        base_leading_pt=6.0,
        base_block_gaps_pt=15.0,
        bounds=bounds,
    )
    assert sol.feasible
    assert 0.88 <= sol.leading_scale <= 1.0
    assert sol.predicted_height_pt <= 495.01

    # Way over budget -> honestly infeasible (never cheats bounds!)
    infeas = solve_vertical_budget(
        available_height_pt=300.0,
        line_count=35,
        linebox_pt=10.5,
        base_leading_pt=6.0,
        bounds=bounds,
    )
    assert not infeas.feasible and infeas.residual_overflow_pt > 0.0

    # Grid / TOC solver
    gsol = solve_toc_or_grid_layout(
        available_width_pt=360.0,
        available_height_pt=490.0,
        row_count=36,
        linebox_pt=9.5,
        base_leading_pt=4.5,
        base_row_gap_pt=1.5,
        columns=2,
        column_gutter_pt=16.0,
    )
    assert gsol.feasible and len(gsol.column_widths_pt) == 2
    assert abs(sum(gsol.column_widths_pt) + 16.0 - 360.0) < 0.1

    # Typst-in-the-loop coordinate solver converges and enforces content guard
    def mock_eval(params: TypographyParams) -> TypesetCandidateEval:
        # Target optimum at leading_scale=0.94, tracking_em=-0.008
        pitch_err = (params.leading_scale - 0.94) * 6.0
        brk_err = abs(params.tracking_em + 0.008) * 12.0
        ov = max(0.0, (params.leading_scale - 0.96) * 400.0)
        return TypesetCandidateEval(
            params=params,
            compiled=True,
            page_count=2 if ov > 0 else 1,
            overflow_pt=ov,
            line_break_error_rate=brk_err,
            pitch_delta_pt=pitch_err,
            cjk_recall=1.0,
            figure_recall=1.0,
            image_xobjects=0,
        )

    res = solve_page_typography_fit(mock_eval, TypographyParams(), bounds=bounds, base_leading_pt=6.0)
    assert res.improved
    assert res.best.page_count == 1
    assert res.best.loss() < res.baseline.loss()


# ---------------------------------------------------------------------------
# V17.4: Character Metrology, Error Attribution & Progressive Overflow Acceptance
# ---------------------------------------------------------------------------


def test_char_metrology_measures_physical_boxes_and_error_signatures():
    # Render a clean synthetic scan line with 6 well-separated glyph blocks
    img = np.full((120, 320), 255, dtype=np.uint8)
    expected_centers_px: list[float] = []
    for i in range(6):
        x0 = 40 + i * 32
        x1 = x0 + 22
        cv2.rectangle(img, (x0, 40), (x1, 64), 10, -1)
        expected_centers_px.append(0.5 * (x0 + x1))

    boxes = measure_line_char_boxes(
        img,
        (36.0, 38.0, 232.0, 66.0),
        "ABCDEF",
        page_width_bp=320.0,
        page_height_bp=120.0,
    )
    assert len(boxes) == 6
    assert all(b.kind == "measured" for b in boxes)
    for box, exp_cx in zip(boxes, expected_centers_px, strict=True):
        assert abs(box.cx_pt - exp_cx) <= 1.5

    # Signature diagnosis: inject +6pt uniform dx, +0.025 intra-line slope, +0.04 vertical slope
    pairs: list[CharAlignmentPair] = []
    for line_idx in range(4):
        src_y = 100.0 + line_idx * 20.0
        for col in range(8):
            src_x = 50.0 + col * 12.0
            x_off = col * 12.0
            dx = 6.0 + 0.025 * x_off + (5.0 if line_idx == 0 else 0.0)
            dy = 0.04 * (src_y - 100.0)
            pairs.append(
                CharAlignmentPair(
                    char="字",
                    src_cx_pt=src_x,
                    src_cy_pt=src_y,
                    ren_cx_pt=src_x + dx,
                    ren_cy_pt=src_y + dy,
                    line_index=line_idx,
                    x_offset_in_line_pt=x_off,
                    is_paragraph_first_line=(line_idx == 0),
                )
            )
    sig = analyze_char_error_signatures(pairs)
    assert sig.uniform_dx_pt is not None and sig.uniform_dx_pt >= 5.5
    assert sig.intra_line_dx_slope is not None and abs(sig.intra_line_dx_slope - 0.025) < 0.005
    assert sig.vertical_dy_slope is not None and abs(sig.vertical_dy_slope - 0.04) < 0.005
    assert sig.first_line_extra_dx_pt is not None and abs(sig.first_line_extra_dx_pt - 5.0) < 0.5


def test_multi_scale_error_attribution_and_progressive_overflow_acceptance():
    # Book-level & template-level aggregation
    tels = [
        {
            "page_number": 5,
            "compiled": True,
            "page_count": 2,
            "overflow_pt": 75.0,
            "cjk_recall": 0.99,
            "figure_recall": 1.0,
            "formula_recall": 1.0,
            "layout": {"pitch_delta_pt": 0.95, "overflow_comparable_only": False},
        },
        {
            "page_number": 6,
            "compiled": True,
            "page_count": 2,
            "overflow_pt": 68.0,
            "cjk_recall": 0.99,
            "figure_recall": 1.0,
            "formula_recall": 1.0,
            "layout": {"pitch_delta_pt": 0.88, "overflow_comparable_only": False},
        },
        {
            "page_number": 15,
            "compiled": True,
            "page_count": 1,
            "overflow_pt": 0.0,
            "cjk_recall": 0.99,
            "figure_recall": 1.0,
            "formula_recall": 1.0,
            "layout": {
                "pitch_delta_pt": 0.82,
                "overflow_comparable_only": False,
                "local_regions": [
                    {"region_id": "R1", "displacement_reliable": True, "displacement_kind": "rigid_shift", "dy_pt": -12.0},
                    {"region_id": "R2", "displacement_reliable": True, "displacement_kind": "rigid_shift", "dy_pt": 14.0},
                ],
            },
        },
    ]
    report = attribute_book_errors(tels, page_to_template={5: "T_toc", 6: "T_toc", 15: "T_body"})
    assert any(e.error_type == "systematic_book_pitch_drift" for e in report.book_errors)
    assert "T_toc" in report.template_errors
    assert any(e.error_type == "template_systematic_overflow" for e in report.template_errors["T_toc"])
    assert any(e.error_type == "opposite_region_shifts" for e in report.page_errors[15])

    # Single-page mild overflow routes to constraint_solver
    mild_errs = attribute_page_errors(
        {"page_number": 20, "compiled": True, "page_count": 2, "overflow_pt": 18.0}
    )
    assert any(e.route == "constraint_solver" and e.error_type == "mild_vertical_overflow" for e in mild_errs)

    # Progressive overflow acceptance: 180pt -> 18pt on same page_count=2 IS accepted!
    ov_heavy = RelationalPageTelemetry(
        page_number=22, compiled=True, page_count=2, overflow_pt=180.0, cjk_recall=0.99, bigram_recall=0.98
    )
    ov_light = ov_heavy.model_copy(update={"overflow_pt": 18.0})
    ok_fwd, reason_fwd = _prefer_candidate_with_reason(ov_light, ov_heavy)
    ok_rev, reason_rev = _prefer_candidate_with_reason(ov_heavy, ov_light)
    assert ok_fwd and reason_fwd == "overflow_pt_reduced"
    assert not ok_rev and reason_rev == "overflow_pt_regressed"

    # Never accept overflow reduction bought by deleting content!
    ov_cheating = ov_light.model_copy(update={"cjk_recall": 0.90})
    ok_cheat, reason_cheat = _prefer_candidate_with_reason(ov_cheating, ov_heavy)
    assert not ok_cheat and reason_cheat == "content_regressed"

    # Unused import guard check
    assert Figure(path="assets/x.svg", box=(0, 0, 10, 10), caption="").path == "assets/x.svg"
