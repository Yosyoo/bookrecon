"""Shared interpretation of hierarchy reports, including historical runs."""

from __future__ import annotations

from typing import Any


def assess_report(report: dict[str, Any]) -> dict:
    pages = report.get("page_telemetry", [])
    figure_policy = str(report.get("figure_policy") or "strict-vector").strip().lower()
    diagnostic, review = {}, {}
    layout = set(report.get("layout_review_pages", []))
    total_verified_raster_only = True
    for tel in pages:
        n = tel["page_number"]
        critical, warnings = [], []
        if tel.get("compiled_via_fallback") or not tel.get("compiled"):
            critical.append("仅有兜底稿")
        if tel.get("page_count", 1) != 1:
            critical.append("分页溢出")
        if tel.get("missing_figures") or tel.get("figure_recall", 1) < 1:
            critical.append("插图缺失")
        if tel.get("unverified_figures") or any(
            isinstance(fv, dict) and fv.get("status") == "unverified"
            for fv in (tel.get("figure_verifications") or [])
        ):
            warnings.append("插图待核")
        if tel.get("missing_tables"):
            critical.append("表格缺失")
        if tel.get("formula_recall", 1) == 0:
            critical.append("未恢复公式")
        elif tel.get("formula_recall", 1) < 1 or tel.get("missing_formulas"):
            warnings.append("公式待核")
        if tel.get("image_xobjects"):
            fig_audits = [
                fa for fa in (tel.get("figure_fidelity_verdicts") or []) if isinstance(fa, dict)
            ]
            all_verified_raster = bool(fig_audits) and all(
                fa.get("status") in {"verified_raster_asset", "unvectorizable_raster_retained", "revectorize_rejected_rolled_back"}
                for fa in fig_audits
            )
            if figure_policy == "fidelity" and all_verified_raster:
                # Fidelity mode explicitly allows audited non-vectorizable rasters with transparent provenance
                pass
            else:
                total_verified_raster_only = False
                if all_verified_raster:
                    critical.append("存在位图(不可无损矢量化已保真保留)")
                else:
                    critical.append("存在位图")
        is_blank_page = bool(tel.get("layout_mode") == "blank" or tel.get("page_status") == "blank")
        if (
            not is_blank_page
            and (
                tel.get("missing_lines")
                or tel.get("cjk_recall", 1) < 0.96
                or tel.get("bigram_recall", 1) < 0.93
                or tel.get("num_token_recall", 1) < 1
            )
        ):
            warnings.append("文字或数字待核")
        if tel.get("fragment_issues"):
            warnings.append("原文片段疑似遗漏或重复")
        if tel.get("char_overlap_collisions"):
            warnings.append("字符疑似重叠")
        if tel.get("bare_math_leaks") or tel.get("literal_dollar_leaks"):
            warnings.append("数学标记外露")
        if n in layout or tel.get("missing_blockquote"):
            warnings.append("版式待核")
        lay_data = tel.get("layout")
        if isinstance(lay_data, dict):
            cpos = lay_data.get("char_pos")
            pos_flag = False
            if isinstance(cpos, dict):
                cov = cpos.get("match_coverage", 0.0) or 0.0
                matched = cpos.get("matched_chars", 0) or 0
                src_n = cpos.get("source_chars", 0) or 0
                p50 = cpos.get("p50_pt")
                p95 = cpos.get("p95_pt")
                if (src_n >= 20 and cov < 0.5) or (
                    matched >= 12 and cov >= 0.4 and ((p50 is not None and p50 >= 12.0) or (p95 is not None and p95 >= 28.0))
                ):
                    pos_flag = True
            brk_err = lay_data.get("line_break_error_rate")
            pitch_err = lay_data.get("pitch_delta_pt")
            local_flag = any(
                (
                    isinstance(lr, dict)
                    and (
                        (lr.get("eligible_breaks", 0) >= 3 and (lr.get("line_break_error_rate") or 0.0) >= 0.25)
                        or (lr.get("pitch_delta_pt") is not None and abs(lr["pitch_delta_pt"]) >= 0.8)
                    )
                )
                for lr in (lay_data.get("local_regions") or [])
            )
            if (
                pos_flag
                or local_flag
                or (brk_err is not None and brk_err >= 0.25)
                or (pitch_err is not None and abs(pitch_err) >= 0.8)
            ):
                warnings.append("几何位置待核")
        dims = tel.get("verification_dimensions") or {}
        if "unaccounted_dark_region" in (dims.get("content") or {}).get("unknown", []):
            warnings.append("原页大面积深色区域未恢复，需复核图文完整性")
        if (dims.get("typography") or {}).get("status") in {"unknown", "fail"}:
            warnings.append("字体或字号待核")
        if not tel.get("visual_verified"):
            warnings.append("尚未通过视觉复核")
        if critical:
            diagnostic[str(n)] = critical
        if warnings:
            review[str(n)] = warnings
    if not pages or report.get("pages") != sum(t.get("page_count", 1) for t in pages):
        diagnostic["全书"] = ["页数或逐页报告异常"]
    if report.get("total_image_xobjects") and not (figure_policy == "fidelity" and total_verified_raster_only):
        diagnostic["全书图像"] = ["合订结果存在位图"]
    return {
        "state": "diagnostic" if diagnostic else "review" if review else "done",
        "figure_policy": figure_policy,
        "diagnostic": diagnostic,
        "review": review,
    }
