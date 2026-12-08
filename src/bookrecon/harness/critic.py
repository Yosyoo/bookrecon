"""Independent Visual QA Critic (`run_visual_qa_critic`) — Generator != Judge!

Renders a high-contrast 3-panel inspection sheet:
  [ LEFT: Original Scan | MIDDLE: Current Render with [F00]..[Fnn] tags | RIGHT: Red/Blue Diff ]
and queries an independent MLLM Judge strictly to hunt for human-visible defects across
6 publishing axes, returning a typed `CriticVerdict` with `P0/P1/P2` severities and `bbox_norm`.
"""

from __future__ import annotations

import json
import re
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..tex.mllm_composer import call_mllm_vision, vlm_is_configured
from ..typst_engine.ir import RichFrame, RichPageIR
from .design_system import BookDesignSystem
from .verifiers import PageLintReport, build_red_blue_diff


class VisualDefect(BaseModel):
    severity: Literal["P0", "P1", "P2"]
    category: Literal["text_math", "font_style", "structure_layout", "spacing_indent", "punctuation"] = "text_math"
    frame_ids: list[str] = Field(default_factory=list)
    description: str
    bbox_norm: tuple[float, float, float, float] | None = None


class CriticVerdict(BaseModel):
    page_number: int
    overall_grade: Literal["A", "B", "C", "D"] = "B"
    p0_count: int = 0
    p1_count: int = 0
    p2_count: int = 0
    summary: str = ""
    defects: list[VisualDefect] = Field(default_factory=list)

    def summary_for_prompt(self, max_items: int = 16) -> str:
        lines = [
            f"Visual QA Critic Grade={self.overall_grade} ({self.p0_count} P0, {self.p1_count} P1, {self.p2_count} P2): {self.summary}"
        ]
        ordered = sorted(self.defects, key=lambda d: {"P0": 0, "P1": 1, "P2": 2}[d.severity])
        for d in ordered[:max_items]:
            fids = ",".join(d.frame_ids) if d.frame_ids else "page"
            lines.append(f"  - [{d.severity}] ({d.category}) [{fids}]: {d.description}")
        return "\n".join(lines)


def build_frame_manifest(page: RichPageIR) -> tuple[str, dict[str, str], dict[str, str]]:
    """Build compact human/LLM-readable manifest with short aliases `F00`..`Fnn`."""
    alias_to_id: dict[str, str] = {}
    id_to_alias: dict[str, str] = {}
    ordered = sorted(
        [f for f in page.frames if f.kind != "rule"],
        key=lambda f: (round(f.y_bp, 1), round(f.x_bp, 1)),
    )
    lines: list[str] = []
    for idx, fr in enumerate(ordered):
        alias = f"F{idx:02d}"
        alias_to_id[alias] = fr.frame_id
        id_to_alias[fr.frame_id] = alias
        y0, y1 = round(fr.y_bp), round(fr.y_bp + fr.height_bp)
        if fr.kind == "grid_row":
            cells = " | ".join(
                f"[{round((c.x_bp - page.margin_left_bp) / max(page.margin_right_bp - page.margin_left_bp, 1.0), 2)}]{c.text}"
                for c in fr.grid_cells
            )
            payload = f"CELLS: {cells}"
        elif fr.kind == "table":
            n_r = len(fr.table_data.rows) if fr.table_data else 0
            n_c = len(fr.table_data.col_widths_frac or []) if fr.table_data else 0
            payload = f"TABLE({n_r}x{n_c})"
        elif fr.kind == "figure":
            payload = f"FIGURE({fr.asset_path or ''})"
        else:
            inl = (
                f" inline_heiti={[fr.text[s.start:s.end] for s in fr.inline_styles]}"
                if fr.inline_styles
                else ""
            )
            # Never silently truncate book paragraphs (prevents Critic from falsely thinking text is truncated!)
            txt_show = fr.text if len(fr.text) <= 1400 else (fr.text[:1400] + " ...[len=" + str(len(fr.text)) + "]")
            payload = f"TEXT: {txt_show!r}{inl}"
        tok = fr.style_token or fr.style_id
        lines.append(
            f"{alias} ({fr.kind}, token={tok}, {fr.font_class} {fr.size_pt}pt, "
            f"y={y0}..{y1}, indent={fr.first_line_indent_bp:.0f}pt): {payload}"
        )
    return "\n".join(lines), alias_to_id, id_to_alias


def build_three_panel_sheet(
    page: RichPageIR,
    scan_gray: np.ndarray,
    ren_gray: np.ndarray,
    id_to_alias: dict[str, str],
    *,
    target_h: int = 1080,
) -> np.ndarray:
    """Build `[ORIGINAL SCAN | RENDER + [Fxx] TAGS | RED=MISSING / BLUE=EXTRA DIFF]`."""
    rh, rw = ren_gray.shape[:2]
    sc_rs = cv2.resize(scan_gray, (rw, rh), interpolation=cv2.INTER_AREA)
    diff_bgr = build_red_blue_diff(scan_gray, ren_gray)

    scale = min(1.0, target_h / max(rh, 1))
    nh = max(240, round(rh * scale))
    nw = max(160, round(rw * scale))

    sc_bgr = cv2.cvtColor(cv2.resize(sc_rs, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    rn_bgr = cv2.cvtColor(cv2.resize(ren_gray, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    df_bgr = cv2.resize(diff_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    # Add a slim right-margin tag strip on the middle Render panel so [F00]..[Fnn] never obscure text
    tag_w = 42
    rn_tagged = np.hstack([rn_bgr, np.full((nh, tag_w, 3), 248, dtype=np.uint8)])
    sy = nh / max(page.height_bp, 1.0)
    last_tag_y = -20
    for fr in sorted([f for f in page.frames if f.kind != "rule"], key=lambda f: f.y_bp):
        alias = id_to_alias.get(fr.frame_id)
        if not alias:
            continue
        ty = int(np.clip(round((fr.y_bp + 0.4 * min(fr.height_bp, 18.0)) * sy), 12, nh - 4))
        if ty < last_tag_y + 11:
            ty = min(nh - 4, last_tag_y + 11)
        last_tag_y = ty
        cv2.line(rn_tagged, (nw - 2, ty - 3), (nw + 4, ty - 3), (180, 120, 40), 1)
        cv2.putText(
            rn_tagged,
            alias,
            (nw + 5, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (180, 60, 20),
            1,
            cv2.LINE_AA,
        )

    sep = np.full((nh, 6, 3), 205, dtype=np.uint8)
    body = np.hstack([sc_bgr, sep, rn_tagged, sep, df_bgr])
    header = np.full((24, body.shape[1], 3), 238, dtype=np.uint8)
    cv2.putText(header, "LEFT: ORIGINAL SCAN (GROUND TRUTH)", (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(header, "MIDDLE: CURRENT RENDER [Fxx TAGS]", (nw + 16, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(header, "RIGHT: DIFF (RED=MISSING, BLUE=EXTRA)", (2 * nw + tag_w + 22, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 180), 1, cv2.LINE_AA)
    return np.vstack([header, body])


def _normalize_frame_refs(
    refs: list[str],
    alias_to_id: dict[str, str],
    valid_ids: set[str],
) -> list[str]:
    out: list[str] = []
    for r in refs:
        tok = str(r).strip().strip("[]")
        if tok in alias_to_id:
            out.append(alias_to_id[tok])
        elif tok in valid_ids:
            out.append(tok)
    return list(dict.fromkeys(out))


def run_visual_qa_critic(
    page: RichPageIR,
    scan_gray: np.ndarray,
    ren_gray: np.ndarray,
    ds: BookDesignSystem,
    lint_report: PageLintReport,
    vlm_config: VLMConfig | None,
) -> tuple[CriticVerdict, np.ndarray]:
    """Run the Independent Visual QA Critic on one page; returns `(CriticVerdict, three_panel_bgr)`."""
    manifest, alias_to_id, id_to_alias = build_frame_manifest(page)
    three_panel = build_three_panel_sheet(page, scan_gray, ren_gray, id_to_alias)

    if not vlm_is_configured(vlm_config):
        # Deterministic offline fallback derived strictly from `lint_report`
        defects = [
            VisualDefect(
                severity=v.severity,
                category="structure_layout" if "COLLISION" in v.code else "text_math",
                frame_ids=v.frame_ids,
                description=f"{v.code}: {v.message}",
                bbox_norm=(
                    (
                        round(v.bbox_bp[0] / max(page.width_bp, 1.0), 3),
                        round(v.bbox_bp[1] / max(page.height_bp, 1.0), 3),
                        round(v.bbox_bp[2] / max(page.width_bp, 1.0), 3),
                        round(v.bbox_bp[3] / max(page.height_bp, 1.0), 3),
                    )
                    if v.bbox_bp
                    else None
                ),
            )
            for v in lint_report.violations
        ]
        grade: Literal["A", "B", "C", "D"] = (
            "A" if lint_report.p0_count == 0 and lint_report.p1_count <= 1 else ("B" if lint_report.p0_count == 0 else "C")
        )
        return (
            CriticVerdict(
                page_number=page.page_number,
                overall_grade=grade,
                p0_count=lint_report.p0_count,
                p1_count=lint_report.p1_count,
                p2_count=lint_report.p2_count,
                summary="Offline deterministic QA (no VLM configured).",
                defects=defects,
            ),
            three_panel,
        )

    assert vlm_config is not None
    prompt = (
        "You are an INDEPENDENT, STRICT Publishing QA Inspector comparing a scanned Chinese book page "
        "against its reconstructed Typst render.\n"
        "Image layout: LEFT = Original Scan (Ground Truth), MIDDLE = Current Render (annotated with [F00]..[Fnn] tags), "
        "RIGHT = Pixel Diff (RED = ink present in original but MISSING/thinner in render; BLUE = extra/shifted ink in render).\n\n"
        f"Book Design System:\n{ds.summary_for_prompt()}\n\n"
        f"Current Frame Manifest:\n{manifest}\n\n"
        f"{lint_report.summary_for_prompt()}\n\n"
        "Inspect LEFT vs MIDDLE carefully (using RIGHT Red/Blue Diff to spot subtle differences!) and report EVERY visible defect:\n"
        "1. `text_math` (P0): Missing/wrong characters, missing subscripts (e.g. `{x}` vs `{x_n}`), missing item numbers `(2)`, "
        "misplaced `(6)`, garbled math (`n uparrow` vs `n个9`), missing `\\int`/symbols, OCR typos (`投` vs `设`, `五台孟县` vs `五台县`), missing table title (`续表`).\n"
        "2. `font_style` (P0): Wrong Chinese font family — e.g. Songti where original is bold Heiti (headings like `习题 1-2`, theorem clauses `(3)`, inline `例3`/`解`/`证`), "
        "OR Songti where original is calligraphic Kaiti (`注明：`, `资料来源：`, analysis remarks after theorems, indented quotes), OR wrong font size jump!\n"
        "3. `structure_layout` (P0): Overlapping frames/figures, figure caption (`图 3-14`) trapped inside prose instead of centered under figure, "
        "two distinct paragraphs merged into one, or one paragraph split awkwardly into two misaligned frames.\n"
        "4. `spacing_indent` (P1): Missing first-line 2em indent, wrong quote left-indent, missing space after bold `解`/`证`/`例N`, broken column alignment.\n"
        "5. `punctuation` (P1): Bare upright math variables (`u`, `dv`, `a`, `c`, `k`, `AB`) next to italic math in STEM prose, unbalanced parens/quotes.\n\n"
        "Be brutally honest and concrete — list up to 12 highest-impact defects (P0 first). Do NOT invent defects that don't exist.\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "overall_grade": "A" | "B" | "C" | "D",\n'
        '  "summary": "1-sentence honest verdict",\n'
        '  "defects": [\n'
        "    {\n"
        '      "severity": "P0" | "P1" | "P2",\n'
        '      "category": "text_math" | "font_style" | "structure_layout" | "spacing_indent" | "punctuation",\n'
        '      "frame_ids": ["F07"],\n'
        '      "description": "Exact description of what LEFT original shows vs MIDDLE render",\n'
        '      "bbox_norm": [0.1, 0.35, 0.9, 0.45]\n'
        "    }\n"
        "  ]\n"
        "}"
    )
    raw = call_mllm_vision(prompt, [three_panel], vlm_config, max_tokens=1600, temperature=0.0)
    if not raw:
        return (
            CriticVerdict(
                page_number=page.page_number,
                overall_grade="B" if lint_report.p0_count == 0 else "C",
                p0_count=lint_report.p0_count,
                p1_count=lint_report.p1_count,
                summary="Critic API returned empty response.",
            ),
            three_panel,
        )
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()
    valid_ids = {f.frame_id for f in page.frames}
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise TypeError("not dict")
    except (ValueError, TypeError):
        return (
            CriticVerdict(
                page_number=page.page_number,
                overall_grade="B" if lint_report.p0_count == 0 else "C",
                p0_count=lint_report.p0_count,
                p1_count=lint_report.p1_count,
                summary="Critic JSON parse fallback.",
            ),
            three_panel,
        )

    defects: list[VisualDefect] = []
    for item in parsed.get("defects", []) or []:
        if not isinstance(item, dict):
            continue
        sev = str(item.get("severity", "P1")).upper()
        if sev not in {"P0", "P1", "P2"}:
            sev = "P1"
        cat = str(item.get("category", "text_math"))
        if cat not in {"text_math", "font_style", "structure_layout", "spacing_indent", "punctuation"}:
            cat = "text_math"
        desc = str(item.get("description", "")).strip()
        if not desc:
            continue
        fids = _normalize_frame_refs(item.get("frame_ids") or [], alias_to_id, valid_ids)
        bn_raw = item.get("bbox_norm")
        bbox_norm: tuple[float, float, float, float] | None = None
        if isinstance(bn_raw, list) and len(bn_raw) == 4:
            try:
                vals = [float(np.clip(float(v), 0.0, 1.0)) for v in bn_raw]
                if vals[2] > vals[0] + 0.01 and vals[3] > vals[1] + 0.01:
                    bbox_norm = (vals[0], vals[1], vals[2], vals[3])
            except (TypeError, ValueError):
                bbox_norm = None
        # If bbox_norm missing, derive from referenced frames!
        if bbox_norm is None and fids:
            fmap: dict[str, RichFrame] = {f.frame_id: f for f in page.frames}
            frs = [fmap[fid] for fid in fids if fid in fmap]
            if frs:
                x0 = min(f.x_bp for f in frs) / max(page.width_bp, 1.0)
                y0 = min(f.y_bp for f in frs) / max(page.height_bp, 1.0)
                x1 = max(f.x_bp + f.width_bp for f in frs) / max(page.width_bp, 1.0)
                y1 = max(f.y_bp + f.height_bp for f in frs) / max(page.height_bp, 1.0)
                bbox_norm = (
                    round(float(np.clip(x0, 0.0, 0.98)), 3),
                    round(float(np.clip(y0, 0.0, 0.98)), 3),
                    round(float(np.clip(x1, 0.02, 1.0)), 3),
                    round(float(np.clip(y1, 0.02, 1.0)), 3),
                )
        defects.append(
            VisualDefect(
                severity=sev,  # type: ignore[arg-type]
                category=cat,  # type: ignore[arg-type]
                frame_ids=fids,
                description=desc,
                bbox_norm=bbox_norm,
            )
        )

    grade_raw = str(parsed.get("overall_grade", "B")).upper()
    if grade_raw not in {"A", "B", "C", "D"}:
        grade_raw = "B"
    return (
        CriticVerdict(
            page_number=page.page_number,
            overall_grade=grade_raw,  # type: ignore[arg-type]
            p0_count=sum(1 for d in defects if d.severity == "P0"),
            p1_count=sum(1 for d in defects if d.severity == "P1"),
            p2_count=sum(1 for d in defects if d.severity == "P2"),
            summary=str(parsed.get("summary", "")).strip(),
            defects=defects,
        ),
        three_panel,
    )
