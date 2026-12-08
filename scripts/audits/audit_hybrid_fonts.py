"""Offline, reproducible source/renderer audit. No model/API requests."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pypdf import PdfReader

from bookrecon.fonts import default_styles, discover_fonts, file_sha256, validate_font
from bookrecon.models import BookSpec, LineSpec, PageSpec, RunSpec
from bookrecon.renderer import render
from bookrecon.rules import add_observed_rules

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/audits/hybrid-audit"


def dump(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def box(item):
    return [
        min(p[0] for p in item["box"]),
        min(p[1] for p in item["box"]),
        max(p[0] for p in item["box"]),
        max(p[1] for p in item["box"]),
    ]


def main():
    rapid = {
        key: json.loads((ROOT / f"results/ocr/rapidocr-probe/{key}-no-cls.json").read_text())
        for key in ["math20", "social12"]
    }
    sources = {}
    for key, directory in [("math20", "e3e4061fbc9c"), ("social12", "d4e43aa4a4d7")]:
        p = Path(rapid[key]["source"])
        request = json.loads(
            (ROOT / f"results/ocr/deepseek-ocr-probe/{directory}/request.json").read_text()
        )
        sources[key] = {
            "corrected_image": str(p),
            "sha256": file_sha256(p),
            "size_px": Image.open(p).size,
            "cached_deepseek_request_sha256": request["image_sha256"],
            "same_exact_image_as_cached_deepseek": file_sha256(p) == request["image_sha256"],
            "coordinate_note": "Audit coordinates refer only to this exact corrected image. Recompute OCR or explicitly transform geometry for different prepared images.",
        }
    math_groups = [
        {"kind": "header", "rapid_ids": [0]},
        {"kind": "example_heading", "rapid_ids": [1]},
        {
            "kind": "display_formula",
            "rapid_ids": [2, 3, 4, 5],
            "source_checked_latex": r"y=|x|=\left\{\begin{array}{ll}-x,&x<0,\\x,&x\geqslant0\end{array}\right.",
            "note": "One displayed cases expression; the left hand side is vertically centered, not a third prose line.",
        },
        {
            "kind": "physical_prose_lines",
            "rapid_ids": [6, 7],
            "keep_separate": True,
            "note": "Rapid6 loses the subscript f of R_f. Source wave underline below the final term is outside the text identity.",
        },
        {"kind": "example_heading", "rapid_ids": [8]},
        {
            "kind": "display_formula",
            "rapid_ids": [9, 10, 11, 12, 13, 14],
            "source_checked_latex": r"y=\operatorname{sgn}x=\left\{\begin{array}{ll}-1,&x<0,\\0,&x=0,\\1,&x>0\end{array}\right.",
            "note": "One displayed three-branch cases expression; independent Rapid boxes are formula members.",
        },
        {"kind": "physical_prose_lines", "rapid_ids": [15, 16], "keep_separate": True},
        {
            "kind": "display_formula",
            "rapid_ids": [17],
            "source_checked_latex": r"x=\operatorname{sgn}x\cdot|x|.",
        },
        {
            "kind": "source_figure_members",
            "rapid_ids": [19, 22, 26, 27],
            "deepseek_box_1000": [196, 433, 465, 555],
            "note": "Keep y-axis, x-axis, absolute-value curve, labels and arrowheads together; origin is italic O, not OCR digit zero. Add only independently checked image padding, approximately 6px on this exact source.",
        },
        {
            "kind": "source_figure_members",
            "rapid_ids": [18, 20, 21, 23, 24, 25],
            "deepseek_box_1000": [530, 388, 822, 553],
            "note": "Keep the central filled point at origin and the two open points at ±1. These geometric relations cannot be inferred from OCR text alone.",
        },
        {"kind": "separate_captions", "rapid_ids": [28, 29], "keep_separate": True},
        {"kind": "physical_prose_line", "rapid_ids": [30]},
        {
            "kind": "one_physical_prose_line_with_missing_math",
            "rapid_ids": [31, 32],
            "source_checked_missing_math": r"\left[\frac{5}{7}\right]",
            "note": "The fraction is entirely absent from Rapid text, in the horizontal gap between both boxes. Union of the text boxes alone does not establish its upper/lower ink extent; source pixel check or a line crop must include the bracket and denominator.",
        },
        {
            "kind": "physical_prose_line",
            "rapid_ids": [33],
            "note": "The word 函数 is a separate original physical line, not part of the following display formula.",
        },
        {"kind": "display_formula", "rapid_ids": [34], "source_checked_latex": "y=[x]"},
        {
            "kind": "physical_prose_lines",
            "rapid_ids": [35, 36, 37, 38],
            "keep_separate": True,
            "note": "Rapid35 loses a closing parenthesis in the domain; DeepSeek observes bold Z. Do not turn paragraph blocks into reflowed lines.",
        },
        {"kind": "example_heading", "rapid_ids": [39]},
        {
            "kind": "display_formula",
            "rapid_ids": [40, 41, 42],
            "source_checked_latex": r"y=f(x)=\left\{\begin{array}{ll}2\sqrt{x},&0\leqslant x\leqslant1,\\1+x,&x>1\end{array}\right.",
            "note": "Keep original slanted inequality glyphs. The left brace is not a literal '[' from Rapid40.",
        },
        {"kind": "physical_prose_line", "rapid_ids": [43]},
        {"kind": "printed_page_label", "rapid_ids": [44], "source_checked_text": "· 5 ·"},
    ]
    for group in math_groups:
        group["rapid_observations"] = [
            {
                "id": i,
                "bbox_corrected_px": box(rapid["math20"]["lines"][i]),
                "text": rapid["math20"]["lines"][i]["text"],
            }
            for i in group["rapid_ids"]
        ]
    dump(
        "line-membership-audit.json",
        {
            "schema_version": "1.0",
            "method": "Independent visual inspection of full corrected pages and Rapid numbered box overlays; no paid calls",
            "sources": sources,
            "content_policy": "Source-checked candidates are suggestions with evidence. This audit does not silently mutate BookSpec or promote OCR content to confirmed.",
            "math20": {
                "rapid_box_count": 45,
                "groups": math_groups,
                "non_ocr_visible_marks": [
                    "header horizontal rule",
                    "wave underlines below 绝对值函数/符号函数/整数部分/阶梯/曲线/取整函数/分段函数",
                ],
                "wave_underline_risk": "Text reconstruction omits these marks unless separately represented. Some text-region boxes end above the lowest wave pixels (e.g. Rapid7 bottom544.7px, wave approximately552px); crop bounds require image evidence, not a fixed text bbox.",
            },
            "social12": {
                "rapid_box_count": 33,
                "physical_line_count_including_header_notes_page": 33,
                "groups": [
                    {"role": "header", "rapid_ids": [0]},
                    {"role": "body", "rapid_ids": list(range(1, 9))},
                    {"role": "quote_kai_candidate", "rapid_ids": list(range(9, 16))},
                    {"role": "body", "rapid_ids": list(range(16, 27))},
                    {"role": "footnote", "rapid_ids": list(range(27, 32))},
                    {"role": "printed_page_label", "rapid_ids": [32]},
                ],
                "raised_footnote_marks": [
                    {
                        "rapid_id": i,
                        "mark": c,
                        "instruction": "Retain in this physical line as a smaller raised text run; avoid standalone math/circled-digit normalization.",
                    }
                    for i, c in [(2, "①"), (6, "②"), (10, "③"), (15, "④")]
                ],
                "preserve_exact_line_members": [
                    {"id": r["id"], "bbox_corrected_px": box(r), "text": r["text"]}
                    for r in rapid["social12"]["lines"]
                ],
                "non_ocr_visible_marks": [
                    "left long header rule",
                    "right short header rule",
                    "footnote separator",
                ],
                "header_short_rule": "Right header segment is about9% of page width; intentionally excluded by generic observed-rule minimum15%. Needs a separately evidence-backed local primitive if retained.",
            },
        },
    )
    paths = [
        Path.home() / f"Library/Fonts/{name}"
        for name in [
            "FangZhengShuSong-GBK-1.ttf",
            "FangZhengKaiTi-GBK-1.ttf",
            "FangZhengHeiTi-GBK-1.ttf",
            "FangZhengFangSong-GBK-1.ttf",
        ]
    ]
    fandol_kai = Path(
        "/usr/local/texlive/2026/texmf-dist/fonts/opentype/public/fandol/FandolKai-Regular.otf"
    )
    if fandol_kai.is_file():
        paths.append(fandol_kai)
    fonts = discover_fonts([p for p in paths if p.is_file()])
    styles = default_styles(fonts)
    samples = [
        ("social_body", rapid["social12"]["lines"][1], "social12"),
        ("social_quote", rapid["social12"]["lines"][9], "social12"),
        ("social_footnote", rapid["social12"]["lines"][27], "social12"),
        ("math_prose", rapid["math20"]["lines"][7], "math20"),
    ]
    chosen = [
        key
        for key, f in fonts.items()
        if key in ["cjk-serif", "cjk-kai"]
        or f.family in ["FZShuSong-Z01", "FZKai-Z03", "FandolKai"]
    ]
    page = PageSpec(id="font-proof", physical_page=1, width=600, height=950)
    comparisons = []
    for font_id in chosen:
        for name, observation, source_key in samples:
            style_id = f"audit-{len(comparisons)}"
            styles[style_id] = styles["body"].model_copy(
                update={"id": style_id, "cjk_font": font_id, "size": 10}
            )
            line_id = f"font-proof:{len(comparisons)}"
            baseline = 40 + len(comparisons) * 52
            page.lines.append(
                LineSpec(
                    id=line_id,
                    page_id=page.id,
                    bbox=(24, baseline - 12, 580, baseline + 4),
                    baseline=baseline,
                    style_id=style_id,
                    order=len(page.lines),
                    runs=[RunSpec(text=observation["text"])],
                    status="candidate",
                )
            )
            coords = box(observation)
            source_book = BookSpec.load(
                ROOT
                / f"results/geometry/prepared/{'social' if source_key == 'social12' else 'math'}/prepared.book.json"
            )
            target_width = (
                (coords[2] - coords[0])
                * source_book.pages[0].width
                / sources[source_key]["size_px"][0]
            )
            comparisons.append(
                {
                    "line_id": line_id,
                    "font_id": font_id,
                    "font_family": fonts[font_id].family,
                    "sample": name,
                    "source_rapid_id": observation["id"],
                    "size_bp": 10,
                    "source_target_width_bp": target_width,
                    "source_text": observation["text"],
                }
            )
    proof = BookSpec(
        id="font-audit",
        title="真实中文字体候选度量",
        input_pdf="",
        input_sha256="",
        input_page_count=1,
        fonts=fonts,
        styles=styles,
        pages=[page],
    )
    artifact = render(proof, OUT / "font-proof", dpi=100)
    for row in comparisons:
        row["actual_tex_metrics_bp"] = artifact.metrics[row["line_id"]]
        row["width_error_bp_at_10bp"] = (
            row["actual_tex_metrics_bp"]["width"] - row["source_target_width_bp"]
        )
        row["size_only_width_fit_candidate_bp"] = (
            10 * row["source_target_width_bp"] / row["actual_tex_metrics_bp"]["width"]
        )
    extracted = PdfReader(artifact.pdf_path).pages[0].extract_text()
    dump(
        "font-and-metrics-audit.json",
        {
            "method": "Actual XeLaTeX fixed-line render, measured hbox width/height/depth converted TeX pt to PDF bp. No font selection is adopted.",
            "font_registry": {
                key: {**value.model_dump(), "unicode_coverage_count": len(validate_font(value))}
                for key, value in fonts.items()
            },
            "candidate_measurements": comparisons,
            "artifact": artifact.model_dump(),
            "circled_mark_extraction_ok": "①④" in extracted
            and not any(c in extracted for c in "➀➃"),
            "interpretation": "A matching advance width does not establish matching glyph shape or weight. Size-only fits are bounded-optimizer proposals, not verified settings. Social quote lines need a separate Kai candidate; raised note marks need separate run styling. Native mathematical Unicode extraction requires structural/source verification beyond ToUnicode.",
        },
    )
    for key in ["math", "social"]:
        original_spec = (
            ROOT / f"results/validation/probe-hybrid/historical-preview/{key}/recognized.book.json"
        )
        if not original_spec.exists():
            continue
        page = BookSpec.load(original_spec).pages[0]
        amended = add_observed_rules(page)
        dump(
            f"{key}-observed-rules.json",
            {
                "source_spec": str(original_spec),
                "note": "Rules measured on the exact geometry image referred by this historical spec; never copy coordinates to another preparation.",
                "rules": [e.model_dump() for e in amended.elements if ":observed-rule:" in e.id],
                "summary": amended.notes[-1],
            },
        )
    print(
        json.dumps(
            {
                "output": str(OUT),
                "font_candidates": chosen,
                "proof_pdf": artifact.pdf_path,
                "circle_extraction_ok": "①④" in extracted,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
