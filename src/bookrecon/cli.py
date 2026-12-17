"""BookRecon CLI: scanned book layout inversion, global-hierarchy VLM & v12 offline facsimile."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from .config import DEFAULT_RUN_DIR, ReconstructionConfig

app = typer.Typer(
    no_args_is_help=True,
    help="BookRecon: scanned book layout inversion, global-hierarchy Typst reconstruction & strict 300-DPI evaluation.",
)
ConfigOption = Annotated[Path | None, typer.Option("--config", "-c", help="YAML config path")]


def emit(value: object) -> None:
    typer.echo(json.dumps(value, ensure_ascii=False, indent=2))


def _load_config(path: Path | None) -> ReconstructionConfig:
    return ReconstructionConfig.load(path)


@app.command()
def doctor(config: ConfigOption = None) -> None:
    """检查本地工具链（Typst、pdftoppm、PaddleOCR-VL、ONNX 字体分类器、书刊字体库）与可选外部 VLM 配置。"""
    import importlib.metadata
    import shutil

    from .content.formula_onnx import get_onnx_formula_recognizer
    from .glyphs.font_detector_onnx import get_onnx_font_detector
    from .glyphs.retrieve import discover_cjk_fonts
    from .local_vl import default_vl_model_dir
    from .measure.dewarp import get_onnx_uvdoc_dewarper
    from .typst_engine.compiler import mitex_available
    from .util import executable
    from .vlm_client import vlm_is_configured

    cfg = _load_config(config)
    tools: dict[str, str | None] = {}
    for name in ("pdftoppm",):
        try:
            tools[name] = executable(name)
        except RuntimeError:
            tools[name] = shutil.which(name)
    try:
        typst_ver: str | None = importlib.metadata.version("typst")
    except importlib.metadata.PackageNotFoundError:
        typst_ver = None

    vl_dir = default_vl_model_dir()
    vl_weights = vl_dir / "model.safetensors"
    fonts = discover_cjk_fonts()
    emit(
        {
            "typst_version": typst_ver,
            "tools": tools,
            "local_paddle_vl_dir": str(vl_dir),
            "local_paddle_vl_ready": vl_weights.is_file(),
            "onnx_font_detector_ready": get_onnx_font_detector() is not None,
            "onnx_formula_recognizer_ready": get_onnx_formula_recognizer() is not None,
            "uvdoc_dewarper_ready": get_onnx_uvdoc_dewarper() is not None,
            "mitex_ready": mitex_available(),
            "cjk_book_fonts_discovered": len(fonts),
            "vlm_configured": vlm_is_configured(cfg.vlm),
            "vlm_model": cfg.vlm.model or None,
            "vlm_base_url": cfg.vlm.base_url or None,
        }
    )


@app.command("measure")
def cmd_measure(
    pdf: Annotated[Path, typer.Argument(exists=True)],
    output: Path = DEFAULT_RUN_DIR / "measure.json",
    exclude: str = "",
    max_pages: int | None = None,
) -> None:
    """[S2] 全分辨率亚像素测量扫描书字距周期、行距、多样式聚类与奇偶页版心。"""
    from .measure import measure_book
    from .util import parse_pages, write_json

    excl = parse_pages(exclude) if exclude.strip() else []
    result = measure_book(pdf, excluded=excl, max_pages=max_pages)
    write_json(output, result.model_dump())
    emit(
        {
            "output": str(output),
            "measured_pages": result.measured_pages,
            "body_pitch_px": (
                result.body_cluster.char_pitch_px.model_dump() if result.body_cluster else None
            ),
            "body_leading_px": (
                result.body_cluster.leading_px.model_dump()
                if (result.body_cluster and result.body_cluster.leading_px)
                else None
            ),
            "secondary_clusters": len(result.secondary_clusters),
        }
    )


@app.command("spec")
def cmd_spec(
    measurement_path: Annotated[Path, typer.Argument(exists=True)],
    output: Path = DEFAULT_RUN_DIR / "spec.json",
    bf_threshold: float = 5.0,
    no_scale_hint: bool = False,
) -> None:
    """[S3] 从 S2 亚像素测量反演全书离散出版规格（尺度、号数、网格、行距、开本）。"""
    from .program import BookMeasurement
    from .spec import invert_book_spec
    from .util import write_json

    meas = BookMeasurement.model_validate(
        json.loads(measurement_path.read_text(encoding="utf-8"))
    )
    inv = invert_book_spec(
        meas, bf_threshold=bf_threshold, use_pdf_scale_hint=not no_scale_hint
    )
    write_json(output, inv.model_dump())
    best = inv.best
    emit(
        {
            "output": str(output),
            "identified": inv.identified,
            "log_bayes_factor": inv.log_bayes_factor,
            "body_size": best.spec.styles["body"].size.model_dump(),
            "tracking_em": best.spec.styles["body"].tracking_em,
            "leading_rule": best.spec.grid.leading_rule.model_dump(),
            "implied_leading_pt": best.implied_leading_pt,
            "n_chars": best.spec.grid.n_chars,
            "m_lines": best.spec.grid.m_lines,
            "estimated_dpi": best.spec.estimated_dpi,
            "trim": best.spec.trim.model_dump() if best.spec.trim else None,
            "secondary_matches": best.secondary_matches,
        }
    )


@app.command("fonts")
def cmd_fonts(
    pdf: Annotated[Path, typer.Argument(exists=True)],
    measure_json: Annotated[Path, typer.Argument(exists=True)],
    output: Path = DEFAULT_RUN_DIR / "fonts-s4",
    max_pages: int = 8,
    reconstruct: bool = False,
) -> None:
    """[S4] 聚合 4x 超分字形图谱、退化域字体检索与可选缺库矢量字体重建。"""
    from .forward import estimate_degradation
    from .glyphs import (
        build_glyph_atlas,
        reconstruct_font_from_atlas,
        retrieve_font_from_atlas,
    )
    from .measure import iter_native_pages
    from .program import BookMeasurement

    meas = BookMeasurement.model_validate(json.loads(measure_json.read_text(encoding="utf-8")))
    if meas.body_cluster is None:
        raise typer.BadParameter("Measurement JSON has no body_cluster")

    sample_imgs = [g for _, g, _, _ in iter_native_pages(pdf, max_pages=min(max_pages, 6))]
    deg = estimate_degradation(sample_imgs)
    atlas = build_glyph_atlas(
        pdf,
        body_pitch_px=meas.body_cluster.char_pitch_px.median,
        degradation=deg,
        output_dir=output / "atlas",
        max_pages=max_pages,
    )
    ret = retrieve_font_from_atlas(atlas, output_path=output / "retrieval.json")
    payload: dict[str, object] = {
        "output": str(output),
        "atlas_chars": len(atlas.entries),
        "atlas_outliers": len(atlas.outliers),
        "library_hit": ret.library_hit,
        "best_font": ret.best.font.model_dump(),
        "best_score": ret.best.combined_score,
        "margin": ret.margin_top1_top2,
        "estimated_delta_px": ret.estimated_delta_px,
    }
    if reconstruct or not ret.library_hit:
        rec = reconstruct_font_from_atlas(
            atlas,
            output / "reconstructed.ttf",
            delta_px=ret.estimated_delta_px,
            meta_output=output / "reconstructed.json",
        )
        payload["reconstructed"] = rec.model_dump()
    emit(payload)


@app.command("decode")
def cmd_decode(
    pdf: Annotated[Path, typer.Argument(exists=True)],
    spec_json: Annotated[Path, typer.Argument(exists=True)],
    retrieval_json: Annotated[Path, typer.Argument(exists=True)],
    output: Path = DEFAULT_RUN_DIR / "decode-s5",
    max_pages: int | None = None,
) -> None:
    """[S5] PP-DocLayoutV3 + RapidOCR + PaddleOCR-VL-1.6 与非文本矢量重建。"""
    from .content import decode_book_to_program
    from .forward import estimate_degradation
    from .glyphs.retrieve import FontRetrievalResult
    from .measure import iter_native_pages
    from .program import SpecInversionResult

    inv = SpecInversionResult.model_validate(json.loads(spec_json.read_text(encoding="utf-8")))
    ret = FontRetrievalResult.model_validate(json.loads(retrieval_json.read_text(encoding="utf-8")))
    sample_imgs = [g for _, g, _, _ in iter_native_pages(pdf, max_pages=4)]
    deg = estimate_degradation(sample_imgs)
    deg = deg.model_copy(update={"delta_px": ret.estimated_delta_px})

    program, pages = decode_book_to_program(
        pdf,
        spec=inv.best.spec,
        cjk_font=ret.best.font,
        degradation=deg,
        output_dir=output,
        max_pages=max_pages,
    )
    emit(
        {
            "output": str(output),
            "book_program": str(output / "book.program.json"),
            "pages": len(pages),
            "lines": sum(len(p.lines) for p in pages),
            "edits": sum(len(ln.edits) for p in pages for ln in p.lines),
            "review_items": sum(len(p.review_items) for p in pages),
            "punctuation_profile": program.spec.punctuation_profile,
        }
    )


def _run_pipeline_impl(
    pdf: Path,
    output: Path,
    pages: str,
    exclude: str,
    atlas_pages: int,
    reconstruct_font: bool,
    engine: str,
    rounds: int,
    config: Path | None,
    dpi: int,
    spec_cache: Path | None = None,
    frozen_manifest: str | None = None,
    figure_policy: str = "strict-vector",
) -> None:
    from .util import parse_pages
    from .v2_pipeline import run_v2_book_pipeline
    from .vlm_client import vlm_is_configured

    cfg = _load_config(config)
    vlm_cfg = cfg.vlm if vlm_is_configured(cfg.vlm) else None
    dec_pages = parse_pages(pages) if pages.strip() else None
    excl = parse_pages(exclude) if exclude.strip() else []
    summary = run_v2_book_pipeline(
        pdf,
        output,
        measure_excluded=excl,
        atlas_max_pages=atlas_pages,
        decode_pages=dec_pages,
        refine_max_rounds=rounds,
        force_reconstruct_font=reconstruct_font,
        vlm_config=vlm_cfg,
        engine=engine,
        dpi=dpi,
        book_spec_cache=spec_cache,
        frozen_manifest=frozen_manifest,
        figure_policy=figure_policy,
    )
    emit(summary)


@app.command("census")
def cmd_census(
    pdf: Annotated[Path, typer.Argument(exists=True)],
    output: Path = DEFAULT_RUN_DIR / "census",
    max_samples: int = 44,
    exemplars: int = 6,
) -> None:
    """[全书普查] 扫描整本书版式共识（奇偶页眉页脚、装饰符、脚注、原型分布与视觉代表页展板）。"""
    import cv2

    from .spec import (
        build_whole_book_detail_crops,
        build_whole_book_visual_boards,
        render_whole_book_exemplars,
        scan_whole_book_census,
    )

    output.mkdir(parents=True, exist_ok=True)
    census = scan_whole_book_census(pdf, max_sample_pages=max_samples, max_exemplars=exemplars)
    (output / "whole_book_census.json").write_text(census.model_dump_json(indent=2), encoding="utf-8")
    ex_grays = render_whole_book_exemplars(pdf, census, dpi=240.0)
    contact, hf = build_whole_book_visual_boards(ex_grays, census)
    details = build_whole_book_detail_crops(ex_grays, census)
    boards: dict[str, str] = {}
    if contact is not None:
        p = output / "whole_book_contact.png"
        cv2.imwrite(str(p), contact)
        boards["contact_sheet"] = str(p)
    if hf is not None:
        p = output / "whole_book_hf.png"
        cv2.imwrite(str(p), hf)
        boards["header_footer_sheet"] = str(p)
    if details is not None:
        p = output / "whole_book_details.png"
        cv2.imwrite(str(p), details)
        boards["detail_sheet"] = str(p)
    emit(
        {
            "output": str(output),
            "census_json": str(output / "whole_book_census.json"),
            "boards": boards,
            "summary": {
                "total_pages": census.total_pages,
                "pages_scanned": census.pages_scanned,
                "scan_seconds": census.scan_seconds,
                "printed_parity_flip": census.printed_parity_flip,
                "header_rule_style": census.header_rule_style,
                "header_rule_confidence": census.header_rule_confidence,
                "header_odd_align": census.header_odd_align,
                "header_even_align": census.header_even_align,
                "footer_present": census.footer_present,
                "footer_odd_align": census.footer_odd_align,
                "footer_even_align": census.footer_even_align,
                "footer_decoration": census.footer_decoration,
                "footnote_marker_style": census.footnote_marker_style,
                "body_divider_rule_frac": census.body_divider_rule_frac,
                "archetype_counts": census.archetype_counts,
                "exemplar_roles": {str(k): v for k, v in census.exemplar_roles.items()},
            },
        }
    )


@app.command("run")
def cmd_run(
    pdf: Annotated[Path, typer.Argument(exists=True)],
    output: Path = DEFAULT_RUN_DIR / "book-out",
    pages: str = "",
    exclude: str = "",
    atlas_pages: int = 8,
    reconstruct_font: bool = False,
    engine: Annotated[
        str,
        typer.Option(
            "--engine",
            help="Reconstruction engine: hierarchy (default), hierarchy_v16 (legacy VLM), or facsimile (offline baseline)",
        ),
    ] = "hierarchy",
    rounds: int = 3,
    config: ConfigOption = None,
    dpi: int = 144,
    spec_cache: Annotated[
        Path | None,
        typer.Option("--spec-cache", help="Reusable whole-book design-system cache directory across chapter runs"),
    ] = None,
    frozen_manifest: Annotated[
        str | None,
        typer.Option("--frozen-manifest", help="Require a matching cached theme manifest SHA-256 for evaluation"),
    ] = None,
    figure_policy: Annotated[
        str,
        typer.Option(
            "--figure-policy",
            help="Figure asset acceptance policy: strict-vector (default, pure-vector goal) or fidelity (allows audited non-vectorizable rasters)",
        ),
    ] = "strict-vector",
) -> None:
    """[全流程重建] 全书版式普查 + 物理测绘与字库检索 + 全书层级约束 VLM 重建（默认），支持历史对照引擎。"""
    _run_pipeline_impl(
        pdf,
        output,
        pages,
        exclude,
        atlas_pages,
        reconstruct_font,
        engine,
        rounds,
        config,
        dpi,
        spec_cache=spec_cache,
        frozen_manifest=frozen_manifest,
        figure_policy=figure_policy,
    )


@app.command("v2-run", hidden=True)
def cmd_v2_run_alias(
    pdf: Annotated[Path, typer.Argument(exists=True)],
    output: Path = DEFAULT_RUN_DIR / "v2-book",
    pages: str = "",
    exclude: str = "",
    atlas_pages: int = 8,
    reconstruct_font: bool = False,
    engine: Annotated[
        str,
        typer.Option(
            "--engine",
            help="Reconstruction engine: hierarchy (default), hierarchy_v16 (legacy VLM), or facsimile (offline baseline)",
        ),
    ] = "hierarchy",
    rounds: int = 3,
    config: ConfigOption = None,
    dpi: int = 144,
) -> None:
    """Backward-compatible alias for `bookrecon run`."""
    _run_pipeline_impl(
        pdf, output, pages, exclude, atlas_pages, reconstruct_font, engine, rounds, config, dpi
    )


@app.command("layout-audit")
def cmd_layout_audit(
    scan_pdf: Annotated[Path, typer.Argument(exists=True)],
    rebuilt_pdf: Annotated[Path, typer.Argument(exists=True)],
    program: Annotated[Path, typer.Option("--program", exists=True)],
    output: Path | None = None,
) -> None:
    """离线核验合订 PDF 的区域几何、中文正文断行与行距，按 book.program.json 对齐。"""
    from .bench.layout import audit_book
    from .util import write_json

    try:
        report = audit_book(scan_pdf, rebuilt_pdf, program)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if output is not None:
        write_json(output, report)
    emit(report)


@app.command("eval")
def cmd_eval(
    scan_pdf: Annotated[Path, typer.Argument(exists=True)],
    rebuilt_pdf: Annotated[Path, typer.Argument(exists=True)],
    pages: Annotated[str, typer.Option("--pages", "-p", help="Source PDF page numbers, e.g. '30,85,225'")],
    stylesheet: Path | None = None,
    native_json: Path | None = None,
    ppi: float = 300.0,
    output: Path | None = None,
) -> None:
    """[严格评测] 300-DPI 零膨胀 strict_eval（像素 IoU/F1、字符碰撞、句号规范、字库审计）。"""
    from .bench.strict_eval import evaluate_l4_strict
    from .measure import iter_native_pages
    from .util import parse_pages, write_json

    pnums = parse_pages(pages)
    needed = set(pnums)
    scans: dict[int, object] = {}
    for pnum, g, _pw, _ph in iter_native_pages(scan_pdf, page_numbers=pnums):
        if pnum in needed:
            scans[pnum] = g
            if len(scans) == len(needed):
                break
    report = evaluate_l4_strict(
        rebuilt_pdf,
        scans,  # type: ignore[arg-type]
        pnums,
        stylesheet_path=stylesheet,
        native_json_path=native_json,
        ppi=ppi,
    )
    if output is not None:
        write_json(output, report.model_dump())
    emit(report.model_dump())


@app.command("discover")
def cmd_discover(
    pdf: Annotated[Path, typer.Argument(exists=True)],
    output: Path | None = None,
    project_dir: Path | None = None,
    max_pages: int = 120,
    max_clusters: int = 8,
    dpi: float = 96.0,
) -> None:
    """[V17.1] 全书低成本版式特征提取、无监督页型聚类与多页型设计草案发现。"""
    from .design import build_design_spec_from_discovery
    from .discovery import discover_book_page_types
    from .evidence import BookEvidenceStore
    from .util import file_hash, write_json

    result = discover_book_page_types(
        pdf,
        max_pages=max_pages,
        max_clusters=max_clusters,
        dpi=dpi,
    )
    w_bp = result.features[0].width_bp if result.features else 524.0
    h_bp = result.features[0].height_bp if result.features else 737.0
    design_draft = build_design_spec_from_discovery(
        result,
        trim_width_pt=w_bp,
        trim_height_pt=h_bp,
        source_sha256=file_hash(pdf),
    )

    if project_dir is not None:
        store = BookEvidenceStore(
            project_dir,
            source_pdf=pdf,
            total_pages=result.total_pages,
        )
        store.save_json_artifact("clustering", result.model_dump(), module_version="17.1")
        store.save_json_artifact("verified_book_design", design_draft.model_dump(), module_version="17.1")

    summary = {
        "source_pdf": str(pdf),
        "total_pages": result.total_pages,
        "pages_analyzed": result.pages_analyzed,
        "elapsed_seconds": result.elapsed_seconds,
        "silhouette_score": result.silhouette_score,
        "cluster_count": len(result.clusters),
        "outlier_pages": result.outlier_pages,
        "clusters": [
            {
                "cluster_id": c.cluster_id,
                "hint": c.hint,
                "page_count": c.page_count,
                "representatives": c.representative_pages(),
                "sample_pages": c.page_numbers[:12],
                "summary": c.summary,
            }
            for c in result.clusters
        ],
        "templates": [
            {
                "template_id": t.template_id,
                "semantic_role": t.semantic_role,
                "cluster_id": t.cluster_id,
                "layout_mode": t.layout_mode,
                "show_header": t.show_header,
                "exemplar_pages": t.exemplar_pages,
            }
            for t in design_draft.templates.values()
        ],
    }
    if output is not None:
        write_json(output, {"discovery": result.model_dump(), "design_draft": design_draft.model_dump()})
    emit(summary)


@app.command("audit-errors")
def cmd_audit_errors(
    report_json: Annotated[Path, typer.Argument(exists=True)],
    output: Path | None = None,
) -> None:
    """[V17.4] 对 hierarchy_report.json 执行全书/页型/页面/区域多尺度误差归因审计。"""
    from .util import write_json
    from .verification import attribute_book_errors

    data = json.loads(report_json.read_text(encoding="utf-8"))
    tels = data.get("page_telemetry") or []
    p2t = {
        int(t["page_number"]): str(t["template_id"])
        for t in tels
        if isinstance(t, dict) and t.get("template_id")
    }
    report = attribute_book_errors(tels, page_to_template=p2t or None)
    payload = report.model_dump()
    if output is not None:
        write_json(output, payload)
    emit(payload)


@app.command()
def studio(port: int = 8765) -> None:
    """启动本地书籍重建工作台。"""
    from .studio.server import serve

    serve(port)



def main() -> None:
    app()


if __name__ == "__main__":
    main()
