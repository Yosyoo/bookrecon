"""BookRecon CLI: unified v2/v3 scanned book inverse typesetting & closed-loop reconstruction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from .config import DEFAULT_RUN_DIR, ReconstructionConfig

app = typer.Typer(
    no_args_is_help=True,
    help="BookRecon: scanned book layout inversion, Stage-A hierarchy discovery & XeLaTeX closed-loop reconstruction.",
)
ConfigOption = Annotated[Path | None, typer.Option("--config", "-c", help="YAML config path")]


def emit(value: object) -> None:
    typer.echo(json.dumps(value, ensure_ascii=False, indent=2))


def _load_config(path: Path | None) -> ReconstructionConfig:
    return ReconstructionConfig.load(path)


@app.command()
def doctor(config: ConfigOption = None) -> None:
    """检查本地工具链（Typst、XeLaTeX、pdftoppm、PaddleOCR、PP-DocLayoutV3、44 书刊字体库）与可选外部 MLLM 配置。"""
    import importlib.metadata
    import shutil

    from .glyphs.retrieve import discover_cjk_fonts
    from .tex.mllm_composer import vlm_is_configured
    from .util import executable

    cfg = _load_config(config)
    tools: dict[str, str | None] = {}
    for name in ("xelatex", "pdftoppm"):
        try:
            tools[name] = executable(name)
        except RuntimeError:
            tools[name] = shutil.which(name)
    try:
        typst_ver: str | None = importlib.metadata.version("typst")
    except importlib.metadata.PackageNotFoundError:
        typst_ver = None

    vl_weights = Path("models/PaddleOCR-VL-1.6/model.safetensors")
    fonts = discover_cjk_fonts()
    emit(
        {
            "typst_version": typst_ver,
            "tools": tools,
            "local_paddle_vl_ready": vl_weights.is_file(),
            "cjk_book_fonts_discovered": len(fonts),
            "vlm_configured": vlm_is_configured(cfg.vlm),
            "vlm_model": cfg.vlm.model or None,
            "vlm_base_url": cfg.vlm.base_url or None,
        }
    )


@app.command("measure")
def v2_measure(
    pdf: Annotated[Path, typer.Argument(exists=True)],
    output: Path = DEFAULT_RUN_DIR / "measure.json",
    exclude: str = "",
    max_pages: int | None = None,
) -> None:
    """[S2] 全分辨率亚像素测量扫描书字距周期、行距、多样式聚类与奇偶页版心（像素域）。"""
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
def v2_spec(
    measurement_path: Annotated[Path, typer.Argument(exists=True)],
    output: Path = DEFAULT_RUN_DIR / "spec.json",
    bf_threshold: float = 5.0,
    no_scale_hint: bool = False,
) -> None:
    """[S3 / M1] 从 S2 亚像素测量反演全书离散出版规格（尺度、号数、网格、行距、开本）。"""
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
def v2_fonts(
    pdf: Annotated[Path, typer.Argument(exists=True)],
    measure_json: Annotated[Path, typer.Argument(exists=True)],
    output: Path = DEFAULT_RUN_DIR / "fonts-s4",
    max_pages: int = 8,
    reconstruct: bool = False,
) -> None:
    """[S4 / M2] 聚合 4x 超分字形图谱、退化域字体检索（44 款书刊字库）与缺库矢量字体重建。"""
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
def v2_decode(
    pdf: Annotated[Path, typer.Argument(exists=True)],
    spec_json: Annotated[Path, typer.Argument(exists=True)],
    retrieval_json: Annotated[Path, typer.Argument(exists=True)],
    output: Path = DEFAULT_RUN_DIR / "decode-s5",
    max_pages: int | None = None,
) -> None:
    """[S5 / M4] PP-DocLayoutV3 + PP-OCRv6 + PaddleOCR-VL-1.6 + 像素级波浪线与非文本矢量重建。"""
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


@app.command("compile")
def v2_compile(
    program_json: Annotated[Path, typer.Argument(exists=True)],
    output: Path = DEFAULT_RUN_DIR / "compile-s6",
    dpi: int = 144,
) -> None:
    """[S6] 将 BookProgram 编译为 NativeDocument 与零位图全矢量 PDF。"""
    from .glyphs.retrieve import CandidateFont, discover_cjk_fonts
    from .program import BookProgram
    from .typeset import compile_and_render_book_program

    program = BookProgram.model_validate(json.loads(program_json.read_text(encoding="utf-8")))
    if not program.fonts or not program.fonts[0].path:
        fonts = discover_cjk_fonts()
        cjk_font = fonts[0]
    else:
        fref = program.fonts[0]
        cjk_font = CandidateFont(
            font_id=fref.font_id,
            family=fref.font_id,
            subfamily="Regular",
            postscript_name=fref.font_id,
            path=fref.path,
            face_index=0,
            sha256=fref.sha256 or "",
        )

    _res, ver = compile_and_render_book_program(program, cjk_font, output, dpi=dpi)
    emit(ver.model_dump(exclude={"page_texts"}))


@app.command("refine")
def v2_refine(
    scan_pdf: Annotated[Path, typer.Argument(exists=True)],
    compiled_pdf: Annotated[Path, typer.Argument(exists=True)],
    program_json: Annotated[Path, typer.Argument(exists=True)],
    output: Path = DEFAULT_RUN_DIR / "refine-s7-s9",
    page: int = 1,
    max_rounds: int = 3,
) -> None:
    """[S7 + S9 / M5 + M6] 网格先验几何联合估计与 MDL 门控残差归因闭环。"""
    from .forward import estimate_degradation, render_pdf_page_gray
    from .loop import refine_page_closed_loop
    from .measure import iter_native_pages
    from .program import BookProgram, DegradationParams, GeometryField, SimilarityTransform

    program = BookProgram.model_validate(json.loads(program_json.read_text(encoding="utf-8")))
    scan_gray = None
    for pnum, g, _pw, _ph in iter_native_pages(scan_pdf):
        if pnum == page:
            scan_gray = g
            break
    if scan_gray is None:
        raise typer.BadParameter(f"Page {page} not found in {scan_pdf}")

    pages_content = program.content.get("pages", [])
    page_idx = next(
        (i for i, p in enumerate(pages_content) if int(p["page_number"]) == page), 0
    )
    p_info = pages_content[page_idx]
    w_bp, h_bp = float(p_info["width_bp"]), float(p_info["height_bp"])
    sh, sw = scan_gray.shape
    s_px_per_pt = 1.0 / program.spec.scale_pt_per_px
    ideal_gray = render_pdf_page_gray(str(compiled_pdf), page_idx, dpi=program.spec.estimated_dpi)
    init_field = GeometryField(
        page_width_bp=w_bp,
        page_height_bp=h_bp,
        scan_width_px=sw,
        scan_height_px=sh,
        similarity=SimilarityTransform(scale_px_per_pt=s_px_per_pt),
    )
    deg = program.degradation or estimate_degradation([scan_gray])
    if not isinstance(deg, DegradationParams):
        deg = DegradationParams.model_validate(deg)

    pitch_px = program.spec.styles["body"].size.size_pt * s_px_per_pt
    line_boxes_px = [
        tuple(float(v) * s_px_per_pt for v in ln["source_bbox_bp"])
        for ln in p_info.get("lines", [])
        if ln.get("source_bbox_bp")
    ]
    res = refine_page_closed_loop(
        ideal_gray=ideal_gray,
        scan_gray=scan_gray,
        init_field=init_field,
        init_degradation=deg,
        line_boxes_px=line_boxes_px,  # type: ignore[arg-type]
        pitch_px=pitch_px,
        output_dir=output,
        page_number=page,
        max_rounds=max_rounds,
    )
    emit(res.model_dump(exclude={"final_field", "iterations"}))


@app.command("v2-run")
def v2_run(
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
            help="Primary typesetting engine: facsimile (v9 Tier-B lightbox 1:1 physical 4-layer), typst (v6 anchored harness default), open (v8 open-layout AI reflowable Typst), or tex (XeLaTeX)",
        ),
    ] = "typst",
    also_tex: bool = False,
    legacy_native: bool = False,
    config: ConfigOption = None,
    dpi: int = 144,
) -> None:
    """[全流程闭环] S2-S4 测绘与字库检索 + Stage-A 层级反演 + Stage-B Typst (v6 锚定 / v7 开放AI) / XeLaTeX 视觉闭环重建。"""
    from .tex.mllm_composer import vlm_is_configured
    from .util import parse_pages
    from .v2_pipeline import run_v2_book_pipeline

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
        force_reconstruct_font=reconstruct_font,
        vlm_config=vlm_cfg,
        engine=engine,
        emit_tex=also_tex or (engine.lower() == "tex"),
        emit_legacy_native=legacy_native,
        dpi=dpi,
    )
    emit(summary)


@app.command("bench")
def v2_bench(
    output: Path = DEFAULT_RUN_DIR / "brb-v0",
    pages: int = 12,
    skip_build: bool = False,
    no_scale_hint: bool = False,
) -> None:
    """[P0+P1] 构建第三方 XeLaTeX+ctex 真值基准 BRB v0 并运行 S2/S3/S8 评测。"""
    from .bench import build_brb_v0, evaluate_brb_p1
    from .util import write_json

    if not skip_build:
        build_brb_v0(output, num_pages=pages)
    summary = evaluate_brb_p1(output, use_pdf_scale_hint=not no_scale_hint)
    write_json(output / "p1-eval.json", summary)
    emit(
        {
            "output": str(output),
            "p1_eval_json": str(output / "p1-eval.json"),
            "book_count": summary["book_count"],
            "p0_max_reg_err_px": summary["p0_max_reg_err_px"],
            "p1_spec_acc": summary["p1_spec_acc"],
            "p1_body_size_acc": summary["p1_body_size_acc"],
            "p1_mean_scale_rel_err_pct": summary["p1_mean_scale_rel_err_pct"],
            "p1_mean_leading_err_pt": summary["p1_mean_leading_err_pt"],
            "p1_mean_sigma_err_px": summary["p1_mean_sigma_err_px"],
        }
    )


@app.command("bench-ablation")
def v2_bench_ablation(
    bench_dir: Annotated[Path, typer.Argument(exists=True)] = DEFAULT_RUN_DIR / "brb-v0",
    pages: int = 4,
) -> None:
    """[P5] 在 BRB 基准上运行完整 A1-A6 消融矩阵与基线对比。"""
    from .bench.ablation import run_ablation_matrix

    summary = run_ablation_matrix(
        bench_dir, eval_pages=pages, output_path=bench_dir / "p5-ablation.json"
    )
    emit(summary["ablations"])


def main() -> None:
    app()


if __name__ == "__main__":
    main()
