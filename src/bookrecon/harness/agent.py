"""BookRecon v6 Tool-Driven Repair Agent Harness (`run_harness_reconstruction_loop`).

Orchestrates the full Harness Engineering loop:
  1. Lock immutable `BookDesignSystem` (S2/S3/S4 metrology + 1-shot MLLM Design Director).
  2. Bind EVERY text frame to its canonical `StyleToken` (zero random size/leading/indent drift).
  3. Bounded micro-alignment Pass 1 (ONLY micro `(dx, dy)` and subtle `tracking_em` — NEVER violates Design System).
  4. Per-page bounded Critic -> Active 300-DPI Zoom -> Structured AST Patch -> Compile & Multi-Dimensional Verify loop.
  5. Full observability via `trace.jsonl`, `harness_report.json`, `design_system.json`, and 3-panel `diff-pXXXX.png`.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..tex.feedback import PageVisualScore, _to_ink_01, evaluate_page_pair
from ..tex.mllm_composer import call_mllm_vision, vlm_is_configured
from ..typst_engine.emitter import TypstCompileResult, compile_book_typst, emit_book_typst
from ..typst_engine.ir import GridColumnCell, InlineStyleSpan, RichBookIR, RichFrame, RichPageIR
from ..typst_engine.prose_norm import normalize_prose_typography
from ..util import write_json
from .critic import CriticVerdict, build_frame_manifest, run_visual_qa_critic
from .design_system import (
    BookDesignSystem,
    apply_design_system_to_book,
    bind_frame_to_token,
    build_book_design_system,
)
from .verifiers import PageLintReport, verify_page

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")


class PageHarnessSummary(BaseModel):
    page_number: int
    initial_lint_p0: int
    final_lint_p0: int
    initial_lint_p1: int
    final_lint_p1: int
    initial_collisions: int
    final_collisions: int
    initial_critic_grade: str
    final_critic_grade: str
    initial_critic_p0: int
    final_critic_p0: int
    final_style_purity: float
    rounds_executed: int
    ops_applied: int
    row_corr: float
    col_corr: float
    ink_iou: float


class HarnessResult(BaseModel):
    design_system: BookDesignSystem
    initial_mean_row_corr: float
    final_mean_row_corr: float
    initial_mean_ink_iou: float
    final_mean_ink_iou: float
    final_overflow_pages: int
    total_lint_p0_before: int = 0
    total_lint_p0_after: int = 0
    total_critic_p0_before: int = 0
    total_critic_p0_after: int = 0
    page_summaries: list[PageHarnessSummary] = Field(default_factory=list)
    page_scores: list[PageVisualScore] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    compile_result: TypstCompileResult
    compare_images: list[str] = Field(default_factory=list)
    diff_images: list[str] = Field(default_factory=list)
    trace_path: str = ""
    report_path: str = ""


def _append_trace(trace_file: Path, record: dict[str, Any]) -> None:
    record.setdefault("ts", round(time.time(), 3))
    with trace_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _count_cjk_on_page(page: RichPageIR) -> int:
    n = 0
    for fr in page.frames:
        n += len(_RE_CJK.findall(fr.text))
        for c in fr.grid_cells:
            n += len(_RE_CJK.findall(c.text))
        if fr.table_data:
            for row in fr.table_data.rows:
                for cell in row:
                    n += len(_RE_CJK.findall(str(cell.get("text", ""))))
    return n


def _build_zoom_strips(
    page: RichPageIR,
    scan_gray: np.ndarray,
    ren_gray: np.ndarray,
    lint_report: PageLintReport,
    verdict: CriticVerdict,
    *,
    max_strips: int = 4,
) -> tuple[list[np.ndarray], list[str]]:
    """Active 300-DPI Visual Zoom Tool: builds crisp `[TOP: ORIGINAL | BOTTOM: RENDER]` strips for defect zones."""
    # Collect vertical bands (y0_bp, y1_bp, priority) from P0/P1 lint violations & critic defects
    bands: list[tuple[float, float, int]] = []
    fmap = {f.frame_id: f for f in page.frames}

    def _add_band(y0: float, y1: float, prio: int) -> None:
        lo = max(0.0, y0 - 8.0)
        hi = min(page.height_bp, y1 + 10.0)
        if hi > lo + 8.0:
            bands.append((lo, hi, prio))

    for v in lint_report.violations:
        if v.severity not in {"P0", "P1"}:
            continue
        prio = 0 if v.severity == "P0" else 1
        if v.bbox_bp is not None:
            _add_band(v.bbox_bp[1], v.bbox_bp[3], prio)
        else:
            frs = [fmap[fid] for fid in v.frame_ids if fid in fmap]
            if frs:
                _add_band(min(f.y_bp for f in frs), max(f.y_bp + f.height_bp for f in frs), prio)

    for d in verdict.defects:
        if d.severity not in {"P0", "P1"}:
            continue
        prio = 0 if d.severity == "P0" else 1
        if d.frame_ids:
            frs = [fmap[fid] for fid in d.frame_ids if fid in fmap]
            if frs:
                _add_band(min(f.y_bp for f in frs), max(f.y_bp + f.height_bp for f in frs), prio)
                continue
        if d.bbox_norm is not None:
            _add_band(d.bbox_norm[1] * page.height_bp, d.bbox_norm[3] * page.height_bp, prio)

    if not bands:
        return [], []

    # Merge overlapping or closely adjacent horizontal bands (cap each strip height at 150pt for crystal clarity)
    bands.sort(key=lambda b: (b[0], b[2]))
    merged: list[list[float]] = []  # [y0, y1, best_prio]
    for y0, y1, prio in bands:
        if not merged:
            merged.append([y0, y1, float(prio)])
        else:
            prev = merged[-1]
            if y0 <= prev[1] + 12.0 and (max(prev[1], y1) - prev[0]) <= 155.0:
                prev[1] = max(prev[1], y1)
                prev[2] = min(prev[2], float(prio))
            else:
                merged.append([y0, y1, float(prio)])

    # Prioritize P0 bands first, then top-to-bottom
    merged.sort(key=lambda b: (b[2], b[0]))
    selected = sorted(merged[:max_strips], key=lambda b: b[0])

    sh, sw = scan_gray.shape[:2]
    rh, rw = ren_gray.shape[:2]
    # Full text-column width + small margin so MLLM sees exact indents & right edges at full scan resolution!
    x0_frac = max(0.0, (page.margin_left_bp - 16.0) / max(page.width_bp, 1.0))
    x1_frac = min(1.0, (page.margin_right_bp + 16.0) / max(page.width_bp, 1.0))

    strips: list[np.ndarray] = []
    descs: list[str] = []
    for idx, (y0_bp, y1_bp, _pr) in enumerate(selected):
        y0_f = y0_bp / max(page.height_bp, 1.0)
        y1_f = y1_bp / max(page.height_bp, 1.0)

        sc_crop = scan_gray[
            max(0, math.floor(y0_f * sh)) : min(sh, math.ceil(y1_f * sh)),
            max(0, math.floor(x0_frac * sw)) : min(sw, math.ceil(x1_frac * sw)),
        ]
        rn_crop = ren_gray[
            max(0, math.floor(y0_f * rh)) : min(rh, math.ceil(y1_f * rh)),
            max(0, math.floor(x0_frac * rw)) : min(rw, math.ceil(x1_frac * rw)),
        ]
        if sc_crop.size < 64 or rn_crop.size < 64:
            continue
        tw = int(np.clip(sc_crop.shape[1], 760, 1280))
        sc_rs = cv2.cvtColor(
            cv2.resize(sc_crop, (tw, max(36, round(sc_crop.shape[0] * tw / max(sc_crop.shape[1], 1)))), interpolation=cv2.INTER_CUBIC),
            cv2.COLOR_GRAY2BGR,
        )
        rn_rs = cv2.cvtColor(
            cv2.resize(rn_crop, (tw, max(36, round(rn_crop.shape[0] * tw / max(rn_crop.shape[1], 1)))), interpolation=cv2.INTER_CUBIC),
            cv2.COLOR_GRAY2BGR,
        )
        bar = np.full((22, tw, 3), 232, dtype=np.uint8)
        label = f"ZOOM #{idx + 1} (y={int(y0_bp)}..{int(y1_bp)}pt)  |  TOP: ORIGINAL SCAN (300DPI)  vs  BOTTOM: CURRENT RENDER"
        cv2.putText(bar, label, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (25, 25, 160), 1, cv2.LINE_AA)
        strips.append(np.vstack([bar, sc_rs, np.full((4, tw, 3), 180, dtype=np.uint8), rn_rs]))
        descs.append(f"Zoom #{idx + 1}: y={int(y0_bp)}..{int(y1_bp)}pt")
    return strips, descs


def _propose_ast_patch(
    page: RichPageIR,
    ds: BookDesignSystem,
    lint_report: PageLintReport,
    verdict: CriticVerdict,
    zoom_strips: list[np.ndarray],
    zoom_descs: list[str],
    vlm_config: VLMConfig,
) -> list[dict[str, Any]] | None:
    """Repair Agent call: inspects full-res 300-DPI zoom strips + lints + critic defects -> typed AST patch ops."""
    manifest, _alias_to_id, _id_to_alias = build_frame_manifest(page)
    valid_tokens = sorted(ds.tokens.keys())

    prompt = (
        "You are a Precision Book Typesetting Repair Agent operating inside a strict Typst Harness.\n"
        "You are given FULL-RESOLUTION 300-DPI zoom strips (`TOP = Original Scan Ground Truth`, `BOTTOM = Current Render`) "
        "for every defective zone on this page, along with the locked Book Design System, deterministic Linter errors, and Visual QA Critic defects.\n\n"
        f"LOCKED BookDesignSystem (you MUST ONLY use these style token names: {valid_tokens}):\n"
        f"{ds.summary_for_prompt()}\n\n"
        f"Current Page Frame Manifest (page {page.page_number}, width={page.width_bp:.1f}pt, height={page.height_bp:.1f}pt, "
        f"margins=[{page.margin_left_bp:.1f}, {page.margin_right_bp:.1f}]):\n{manifest}\n\n"
        f"{lint_report.summary_for_prompt()}\n\n"
        f"{verdict.summary_for_prompt()}\n\n"
        f"Attached Zoom Strips: {', '.join(zoom_descs)}\n\n"
        "Emit the MINIMAL, EXACT list of structured AST patch operations to fix ALL P0 and P1 defects shown in the zoom strips:\n"
        "Allowed operations (`op`):\n"
        '1. `{"op": "set_style_token", "frame_id": "F12", "token": "theorem" | "kaiti_analysis" | "table_note" | "section_heading" | "exercise" | "body" | ...}`\n'
        '   -> Use when font family, size, or indent is wrong (e.g. Songti -> `theorem` Heiti, Songti -> `kaiti_analysis` Kaiti, `注明`/`资料来源` -> `table_note`, `习题 1-2` -> `section_heading`).\n'
        '2. `{"op": "update_text", "frame_id": "F05", "text": "corrected text", "token": "(optional) new_token", "inline_heiti_prefix": "(optional) e.g. 例3 or 解 or 证 or 柯西中值定理"}`\n'
        "   -> Fix OCR typos (`投`->`设`, `五台孟县`->`五台县`, `抗`->`扛`), missing subscripts (`{x}`->`$\\{x_n\\}$`), missing math symbols (`\\int`, `\\lim`), "
        "garbled math (`n\\text{个}9` instead of `n\\uparrow`), bare upright math variables in STEM (`$u$`, `$\\mathrm{d}v$`, `$a$`, `$c$`, `$k$`, `$AB$`), "
        "balanced Chinese parentheses/quotes (`（...）`, `‘...’`), and wavy underlines (`\\uwave{...}`).\n"
        "   -> When `inline_heiti_prefix` is set (like `解`, `证`, `例3`), start `text` directly with that prefix + 1 space + rest (the harness automatically styles it bold Heiti with proper publisher wide spacing!).\n"
        '3. `{"op": "update_grid_row", "frame_id": "F08", "cells": [{"x_frac": 0.05, "text": "(1) ..."}, {"x_frac": 0.45, "text": "(2) ..."}]}`\n'
        "   -> Fix missing item numbers like `(2)`, misplaced `(6)`, garbled math in multi-column exercise/formula rows. `x_frac` is relative horizontal start in [0.0, 0.92] of text column width.\n"
        '4. `{"op": "merge_frames", "frame_ids": ["F18", "F19"], "token": "exercise", "text": "merged complete paragraph text", "inline_heiti_prefix": ""}`\n'
        "   -> Reunite one paragraph that was broken across two frames (e.g. `4.` split from `的绝对值...`), keeping the top frame's y position.\n"
        '5. `{"op": "split_frame", "frame_id": "F11", "frames": [{"kind": "prose"|"display_math"|"grid_row", "token": "body", "y_frac": 0.0, "h_frac": 0.5, "text": "...", "inline_heiti_prefix": ""}]}`\n'
        "   -> Split two distinct paragraphs that were wrongly merged, OR detach a trapped figure caption (`图 3-14`) from a prose paragraph!\n"
        '6. `{"op": "add_frame", "kind": "prose", "token": "figure_caption" | "table_caption", "x_bp": 260.0, "y_bp": 418.0, "width_bp": 140.0, "height_bp": 14.0, "text": "图 3-14"}`\n'
        "   -> Restore a missing/swallowed element (such as `续表` above a table or a detached `图 3-14` centered right under its figure).\n"
        '7. `{"op": "delete_frame", "frame_id": "F20"}` -> Delete duplicate/garbage phantom frame.\n'
        '8. `{"op": "nudge_frame", "frame_id": "F14", "dy_bp": 6.0, "dx_bp": 0.0}` -> Resolve small vertical/horizontal collision.\n\n'
        "STRICT RULES:\n"
        "- NEVER drop valid Chinese text or formulas from healthy frames.\n"
        "- NEVER invent custom font sizes; ALWAYS choose a valid token from `BookDesignSystem`.\n"
        "- For `display_math`, put pure LaTeX in `text` WITHOUT outer `$$`.\n"
        "- For `prose`, wrap inline math in `$...$` (do NOT wrap Chinese prose in `$...$`).\n"
        "Return ONLY valid JSON:\n"
        '{"ops": [ ... ]}'
    )
    raw = call_mllm_vision(prompt, zoom_strips, vlm_config, max_tokens=2400, temperature=0.0)
    if not raw:
        return None
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()
    try:
        parsed = json.loads(raw)
        ops = parsed.get("ops") if isinstance(parsed, dict) else None
        return ops if isinstance(ops, list) else None
    except ValueError:
        return None


def _ensure_leadin_space(text: str, prefix: str) -> str:
    """Insert canonical double-space wide-gap marker right after bold lead-in (`例3`, `解`, `证`, `柯西中值定理`)."""
    if not prefix or not text.startswith(prefix):
        return text
    rest = text[len(prefix) :].lstrip()
    if not rest:
        return text
    # `\u3000` or explicit `  ` triggers emitter's `#h(0.55em)` wide spacing cleanly
    return f"{prefix}  {rest}"


def _apply_ast_patch_ops(
    page: RichPageIR,
    ops: list[dict[str, Any]],
    ds: BookDesignSystem,
    alias_to_id: dict[str, str],
) -> int:
    """Apply typed AST patch operations to `page` while strictly enforcing `BookDesignSystem` tokens."""
    applied = 0
    col_w = max(120.0, page.margin_right_bp - page.margin_left_bp)

    def _resolve(ref: Any) -> str:
        s = str(ref or "").strip().strip("[]")
        return alias_to_id.get(s, s)

    def _find(fid: str) -> tuple[int, RichFrame] | None:
        for i, f in enumerate(page.frames):
            if f.frame_id == fid:
                return i, f
        return None

    def _clean_text(txt: str, kind: str, prefix: str = "") -> str:
        t = txt.strip()
        if kind == "display_math":
            return re.sub(r"^\$\$|\$\$$", "", t).strip()
        if kind in {"prose", "footnote"}:
            t = normalize_prose_typography(t, math_mode=ds.math_inline_normalize)
            if prefix and t.startswith(prefix):
                t = _ensure_leadin_space(t, prefix)
        return t

    for op_idx, item in enumerate(ops):
        if not isinstance(item, dict):
            continue
        op = str(item.get("op", "")).strip()

        if op == "set_style_token":
            fid = _resolve(item.get("frame_id"))
            tok = str(item.get("token", "")).strip()
            found = _find(fid)
            if found and tok in ds.tokens:
                _, fr = found
                bind_frame_to_token(fr, tok, page, ds)
                applied += 1

        elif op == "update_text":
            fid = _resolve(item.get("frame_id"))
            found = _find(fid)
            new_txt = str(item.get("text", "")).strip()
            if found and new_txt:
                _, fr = found
                pref = str(item.get("inline_heiti_prefix", "")).strip()
                tok = str(item.get("token", "")).strip()
                # If upgrading a misclassified `display_math` line that actually contains CJK prose + `$...$` -> `prose`!
                if fr.kind == "display_math" and (
                    tok in {"body", "body_flush", "exercise", "exercise_flush", "theorem", "kaiti_analysis"}
                    or (len(_RE_CJK.findall(new_txt)) >= 3 and "$" in new_txt)
                ):
                    fr.kind = "prose"
                    if not tok or tok not in ds.tokens:
                        tok = "body"
                fr.text = _clean_text(new_txt, fr.kind, pref)
                if pref and fr.kind == "prose" and fr.text.startswith(pref):
                    fr.inline_styles = [InlineStyleSpan(start=0, end=len(pref), font_class="heiti")]
                elif "inline_heiti_prefix" in item and not pref:
                    fr.inline_styles = []
                if tok in ds.tokens:
                    bind_frame_to_token(fr, tok, page, ds)
                elif fr.style_token in ds.tokens:
                    bind_frame_to_token(fr, fr.style_token, page, ds)
                applied += 1

        elif op == "update_grid_row":
            fid = _resolve(item.get("frame_id"))
            found = _find(fid)
            raw_cells = item.get("cells")
            if found and isinstance(raw_cells, list) and raw_cells:
                _, fr = found
                g_cells: list[GridColumnCell] = []
                for ci, cd in enumerate(raw_cells):
                    if isinstance(cd, str):
                        ct = cd.strip()
                        xf = ci / max(len(raw_cells), 1)
                    elif isinstance(cd, dict):
                        ct = str(cd.get("text", "")).strip()
                        xf = float(np.clip(float(cd.get("x_frac", ci / max(len(raw_cells), 1))), 0.0, 0.90))
                    else:
                        continue
                    if not ct:
                        continue
                    # Auto-wrap raw LaTeX math commands in grid cells if agent omitted `$...$`!
                    if "$" not in ct and re.search(r"\\(?:begin|left|frac|lim|int|sqrt|underbrace)\b", ct):
                        m_lbl = re.match(r"^(\s*(?:[\(（]\d+[\)）]|解|证)\s*)(.+)$", ct, flags=re.DOTALL)
                        if m_lbl:
                            ct = f"{m_lbl.group(1)}${m_lbl.group(2).strip()}$"
                        else:
                            ct = f"${ct}$"
                    ct = normalize_prose_typography(ct, math_mode=False)
                    nxt_xf = 1.0
                    if ci + 1 < len(raw_cells):
                        nxt = raw_cells[ci + 1]
                        if isinstance(nxt, dict) and "x_frac" in nxt:
                            nxt_xf = float(np.clip(float(nxt["x_frac"]), xf + 0.06, 1.0))
                        else:
                            nxt_xf = float(np.clip((ci + 1) / max(len(raw_cells), 1), xf + 0.06, 1.0))
                    cx = round(page.margin_left_bp + xf * col_w, 2)
                    cw = round(max(24.0, (nxt_xf - xf) * col_w - 4.0), 2)
                    g_cells.append(GridColumnCell(x_bp=cx, width_bp=cw, text=ct))
                if g_cells:
                    fr.kind = "grid_row"
                    fr.grid_cells = g_cells
                    fr.text = ""
                    # Uniform size from body/exercise token
                    ex_tok = ds.tokens.get("exercise") or ds.tokens.get("body")
                    if ex_tok and fr.size_pt < ex_tok.size_pt - 0.5:
                        fr.size_pt = ex_tok.size_pt
                    applied += 1

        elif op == "merge_frames":
            fids = [_resolve(x) for x in (item.get("frame_ids") or [])]
            found_list = [_find(fid) for fid in fids]
            valid_found = [f for f in found_list if f is not None]
            new_txt = str(item.get("text", "")).strip()
            if len(valid_found) >= 2 and new_txt:
                valid_found.sort(key=lambda t: t[1].y_bp)
                first_fr = valid_found[0][1]
                last_fr = valid_found[-1][1]
                pref = str(item.get("inline_heiti_prefix", "")).strip()
                first_fr.text = _clean_text(new_txt, "prose", pref)
                first_fr.height_bp = round(max(first_fr.height_bp, (last_fr.y_bp + last_fr.height_bp) - first_fr.y_bp), 2)
                first_fr.line_count = max(2, sum(f.line_count for _, f in valid_found))
                if pref and first_fr.text.startswith(pref):
                    first_fr.inline_styles = [InlineStyleSpan(start=0, end=len(pref), font_class="heiti")]
                tok = str(item.get("token", "")).strip()
                if tok in ds.tokens:
                    bind_frame_to_token(first_fr, tok, page, ds)
                elif first_fr.style_token in ds.tokens:
                    bind_frame_to_token(first_fr, first_fr.style_token, page, ds)
                drop_ids = {f.frame_id for _, f in valid_found[1:]}
                page.frames = [f for f in page.frames if f.frame_id not in drop_ids]
                applied += 1

        elif op == "split_frame":
            fid = _resolve(item.get("frame_id"))
            found = _find(fid)
            sub_specs = item.get("frames")
            if found and isinstance(sub_specs, list) and len(sub_specs) >= 2:
                idx_f, base_fr = found
                new_frs: list[RichFrame] = []
                for sk, sd in enumerate(sub_specs):
                    if not isinstance(sd, dict):
                        continue
                    kd = str(sd.get("kind", "prose"))
                    if kd not in {"prose", "display_math", "grid_row"}:
                        kd = "prose"
                    yf = float(np.clip(float(sd.get("y_frac", sk / len(sub_specs))), 0.0, 0.95))
                    hf = float(np.clip(float(sd.get("h_frac", 1.0 / len(sub_specs))), 0.12, 1.0))
                    pref = str(sd.get("inline_heiti_prefix", "")).strip()
                    txt_s = _clean_text(str(sd.get("text", "")), kd, pref)
                    if not txt_s:
                        continue
                    nf = RichFrame(
                        frame_id=f"{base_fr.frame_id}-sp{op_idx}_{sk}",
                        kind=kd,  # type: ignore[arg-type]
                        x_bp=base_fr.x_bp,
                        y_bp=round(base_fr.y_bp + yf * base_fr.height_bp, 2),
                        width_bp=base_fr.width_bp,
                        height_bp=round(max(12.0, hf * base_fr.height_bp), 2),
                        font_class=base_fr.font_class,
                        size_pt=base_fr.size_pt,
                        leading_pt=base_fr.leading_pt,
                        align="center" if kd == "display_math" else base_fr.align,
                        text=txt_s,
                        inline_styles=(
                            [InlineStyleSpan(start=0, end=len(pref), font_class="heiti")]
                            if (pref and kd == "prose" and txt_s.startswith(pref))
                            else []
                        ),
                        line_count=max(1, round(base_fr.line_count * hf)),
                    )
                    tok = str(sd.get("token", "")).strip()
                    if kd == "prose" and tok in ds.tokens:
                        bind_frame_to_token(nf, tok, page, ds)
                    elif kd == "prose" and base_fr.style_token in ds.tokens:
                        bind_frame_to_token(nf, base_fr.style_token, page, ds)
                    new_frs.append(nf)
                if new_frs:
                    page.frames = page.frames[:idx_f] + new_frs + page.frames[idx_f + 1 :]
                    applied += 1

        elif op == "add_frame":
            kd = str(item.get("kind", "prose"))
            if kd not in {"prose", "display_math"}:
                kd = "prose"
            txt_a = _clean_text(str(item.get("text", "")), kd)
            if txt_a:
                x_bp = float(np.clip(float(item.get("x_bp", page.margin_left_bp)), 4.0, page.width_bp - 24.0))
                y_bp = float(np.clip(float(item.get("y_bp", 40.0)), 4.0, page.height_bp - 16.0))
                w_bp = float(np.clip(float(item.get("width_bp", col_w)), 24.0, page.width_bp - x_bp))
                h_bp = float(np.clip(float(item.get("height_bp", 16.0)), 10.0, 200.0))
                nf = RichFrame(
                    frame_id=f"p{page.page_number:04d}-add-{op_idx:02d}",
                    kind=kd,  # type: ignore[arg-type]
                    x_bp=round(x_bp, 2),
                    y_bp=round(y_bp, 2),
                    width_bp=round(w_bp, 2),
                    height_bp=round(h_bp, 2),
                    text=txt_a,
                    align="center" if kd == "display_math" else "left",
                )
                tok = str(item.get("token", "")).strip()
                if kd == "prose" and tok in ds.tokens:
                    bind_frame_to_token(nf, tok, page, ds, preserve_wrap_width=True)
                    # Keep explicit position for figure_caption or left-aligned `续表`
                    if tok == "figure_caption":
                        nf.x_bp = round(x_bp, 2)
                        nf.width_bp = round(w_bp, 2)
                        nf.align = "center"
                    elif txt_a.strip() == "续表":
                        nf.x_bp = round(page.margin_left_bp, 2)
                        nf.align = "left"
                page.frames.append(nf)
                applied += 1

        elif op == "delete_frame":
            fid = _resolve(item.get("frame_id"))
            before_n = len(page.frames)
            page.frames = [f for f in page.frames if f.frame_id != fid]
            if len(page.frames) < before_n:
                applied += 1

        elif op == "nudge_frame":
            fid = _resolve(item.get("frame_id"))
            found = _find(fid)
            if found:
                _, fr = found
                dy = float(np.clip(float(item.get("dy_bp", 0.0)), -36.0, 36.0))
                dx = float(np.clip(float(item.get("dx_bp", 0.0)), -36.0, 36.0))
                fr.y_bp = round(max(4.0, fr.y_bp + dy), 2)
                fr.x_bp = round(max(4.0, fr.x_bp + dx), 2)
                applied += 1

    return applied


def _run_bounded_micro_align(
    cur_ir: RichBookIR,
    scan_grays: dict[int, np.ndarray],
    s_inks: dict[int, np.ndarray],
    r_inks: dict[int, np.ndarray],
    init_scores: list[PageVisualScore],
    compile_fn: Any,
) -> tuple[TypstCompileResult, list[PageVisualScore], dict[int, np.ndarray], dict[int, np.ndarray], int]:
    """Bounded Pass 1 micro-alignment: ONLY tiny `(dx, dy)` and subtle `tracking_em`.

    STRICT HARNESS INVARIANT: NEVER mutates `size_pt`, `leading_pt`, `first_line_indent_bp`, or `font_class`!
    """
    cand_ir = cur_ir.model_copy(deep=True)
    n_adj = 0
    for pg in cand_ir.pages:
        if pg.page_number not in s_inks:
            continue
        s_ink = s_inks[pg.page_number]
        r_ink = r_inks[pg.page_number]
        rh, rw = r_ink.shape[:2]
        sx = rw / max(pg.width_bp, 1.0)
        sy = rh / max(pg.height_bp, 1.0)
        for fr in pg.frames:
            if fr.kind in {"rule", "figure", "table"}:
                continue
            x0 = max(0, math.floor((fr.x_bp - 4.0) * sx))
            y0 = max(0, math.floor((fr.y_bp - 4.0) * sy))
            x1 = min(rw, math.ceil((fr.x_bp + fr.width_bp + 4.0) * sx))
            y1 = min(rh, math.ceil((fr.y_bp + fr.height_bp + 4.0) * sy))
            if x1 <= x0 + 12 or y1 <= y0 + 12:
                continue
            sc, rc = s_ink[y0:y1, x0:x1], r_ink[y0:y1, x0:x1]
            if float(sc.max()) <= 0.2 or float(rc.max()) <= 0.2:
                continue
            (dx_px, dy_px), _resp = cv2.phaseCorrelate(rc.astype(np.float32), sc.astype(np.float32))
            dy_bp = float(np.clip(dy_px / max(sy, 1e-4), -3.5, 3.5))
            dx_bp = float(np.clip(dx_px / max(sx, 1e-4), -4.0, 4.0))
            if abs(dy_bp) >= 0.8:
                fr.y_bp = round(max(4.0, fr.y_bp + 0.70 * dy_bp), 2)
                n_adj += 1
            if fr.kind in {"header", "folio", "grid_row"} and abs(dx_bp) >= 1.2:
                fr.x_bp = round(max(4.0, fr.x_bp + 0.65 * dx_bp), 2)
                n_adj += 1
            # Subtle tracking micro-nudge ONLY for long paragraphs (line_count >= 4) to match line wraps
            if fr.kind == "prose" and fr.line_count >= 4:
                s_ys = np.where(sc.mean(axis=1) > 0.01)[0]
                r_ys = np.where(rc.mean(axis=1) > 0.01)[0]
                if len(s_ys) >= 2 and len(r_ys) >= 2:
                    h_ratio = float((r_ys[-1] - r_ys[0]) / max(s_ys[-1] - s_ys[0], 1.0))
                    if h_ratio < 0.90:
                        fr.tracking_em = round(float(np.clip(fr.tracking_em + 0.018, -0.015, 0.045)), 4)
                        n_adj += 1
                    elif h_ratio > 1.08:
                        fr.tracking_em = round(float(np.clip(fr.tracking_em - 0.015, -0.015, 0.045)), 4)
                        n_adj += 1

    if n_adj == 0:
        res, scs, si, ri = compile_fn(cur_ir)
        return res, scs, si, ri, 0

    c_res, c_scores, c_si, c_ri = compile_fn(cand_ir)
    old_map = {ps.page_number: ps for ps in init_scores}
    new_map = {ps.page_number: ps for ps in c_scores}
    kept = False
    reverted = False
    for idx_p, pg in enumerate(cand_ir.pages):
        o_ps, n_ps = old_map.get(pg.page_number), new_map.get(pg.page_number)
        if o_ps and n_ps:
            if (0.5 * n_ps.row_profile_corr + 0.5 * n_ps.ink_iou) >= (0.5 * o_ps.row_profile_corr + 0.5 * o_ps.ink_iou) - 0.003:
                cur_ir.pages[idx_p] = pg
                kept = True
            else:
                reverted = True
    if kept:
        if reverted:
            c_res, c_scores, c_si, c_ri = compile_fn(cur_ir)
        return c_res, c_scores, c_si, c_ri, n_adj
    res, scs, si, ri = compile_fn(cur_ir)
    return res, scs, si, ri, 0


def _save_compare_images(
    book_ir: RichBookIR,
    scan_grays: dict[int, np.ndarray],
    compile_res: TypstCompileResult,
    output_dir: Path,
) -> list[str]:
    paths: list[str] = []
    for idx, pg in enumerate(book_ir.pages):
        if idx >= len(compile_res.page_images) or pg.page_number not in scan_grays:
            continue
        ren_bgr = cv2.imread(compile_res.page_images[idx])
        if ren_bgr is None:
            continue
        sc_bgr = cv2.cvtColor(scan_grays[pg.page_number], cv2.COLOR_GRAY2BGR)
        h_t = ren_bgr.shape[0]
        w_s = round(sc_bgr.shape[1] * h_t / max(sc_bgr.shape[0], 1))
        sc_rs = cv2.resize(sc_bgr, (w_s, h_t), interpolation=cv2.INTER_AREA)
        sep = np.full((h_t, 12, 3), 225, dtype=np.uint8)
        out_p = output_dir / f"compare-p{pg.page_number:04d}.png"
        cv2.imwrite(str(out_p), np.hstack([sc_rs, sep, ren_bgr]))
        paths.append(str(out_p))
    return paths


def run_harness_reconstruction_loop(
    book_ir: RichBookIR,
    scan_grays: dict[int, np.ndarray],
    output_dir: str | Path,
    *,
    vlm_config: VLMConfig | None = None,
    max_rounds: int = 3,
    ppi: float = 144.0,
) -> HarnessResult:
    """Execute the full BookRecon v6 Agent Harness Engineering closed loop."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    asset_dir = out / "assets"
    trace_file = out / "trace.jsonl"
    if trace_file.exists():
        trace_file.unlink()

    cur_ir = book_ir.model_copy(deep=True)
    actions: list[str] = []

    # 1. Lock Immutable BookDesignSystem (Metrology + 1-shot MLLM Design Director)
    ds = build_book_design_system(cur_ir, scan_grays, vlm_config=vlm_config)
    apply_design_system_to_book(cur_ir, ds)
    write_json(out / "design_system.json", ds.model_dump())
    _append_trace(trace_file, {"stage": "design_system_locked", "source": ds.source, "domain": ds.book_domain, "folio": ds.folio_template})
    actions.append(f"design_system_locked({ds.source},domain={ds.book_domain},table_note={ds.table_note_font_class})")

    def _compile_and_score(ir: RichBookIR) -> tuple[TypstCompileResult, list[PageVisualScore], dict[int, np.ndarray], dict[int, np.ndarray]]:
        typ_src = emit_book_typst(ir, asset_staging_dir=asset_dir)
        res = compile_book_typst(typ_src, ir.palette, out, ppi=ppi)
        p_scores: list[PageVisualScore] = []
        s_inks: dict[int, np.ndarray] = {}
        r_inks: dict[int, np.ndarray] = {}
        for i, pg in enumerate(ir.pages):
            if i >= len(res.page_images) or pg.page_number not in scan_grays:
                continue
            ren_g = cv2.imread(res.page_images[i], cv2.IMREAD_GRAYSCALE)
            if ren_g is None:
                continue
            ps, _hm = evaluate_page_pair(scan_grays[pg.page_number], ren_g, pg.page_number)
            p_scores.append(ps)
            rh, rw = ren_g.shape[:2]
            sc_rs = cv2.resize(scan_grays[pg.page_number], (rw, rh), interpolation=cv2.INTER_AREA)
            s_inks[pg.page_number] = _to_ink_01(sc_rs)
            r_inks[pg.page_number] = _to_ink_01(ren_g)
        return res, p_scores, s_inks, r_inks

    # 2. Pass 0 Compile + Bounded Micro-Alignment (strictly preserving Design System!)
    best_res, cur_scores, s_inks, r_inks = _compile_and_score(cur_ir)
    init_row = float(np.mean([p.row_profile_corr for p in cur_scores])) if cur_scores else 0.0
    init_iou = float(np.mean([p.ink_iou for p in cur_scores])) if cur_scores else 0.0

    best_res, cur_scores, s_inks, r_inks, n_micro = _run_bounded_micro_align(
        cur_ir, scan_grays, s_inks, r_inks, cur_scores, _compile_and_score
    )
    if n_micro > 0:
        actions.append(f"bounded_micro_align(n={n_micro})")

    def _auto_clear_vertical_overlaps(pg_idx: int) -> bool:
        """Deterministic physics guard: if a multi-line prose frame physically collides with the frame right below,
        push the lower frame down just enough to eliminate glyph overlap (bounded <= 14pt)!"""
        import pdfplumber

        pg = cur_ir.pages[pg_idx]
        try:
            with pdfplumber.open(best_res.pdf_path) as pdf:
                if pg_idx >= len(pdf.pages):
                    return False
                words = pdf.pages[pg_idx].extract_words(keep_blank_chars=False, use_text_flow=False, x_tolerance=2.0, y_tolerance=2.0)
        except Exception:  # noqa: BLE001
            return False
        if not words:
            return False

        ordered = sorted(
            [f for f in pg.frames if f.kind in {"prose", "display_math", "grid_row"}],
            key=lambda f: f.y_bp,
        )
        moved = False
        for idx_f in range(len(ordered) - 1):
            a = ordered[idx_f]
            b = ordered[idx_f + 1]
            if a.kind != "prose":
                continue
            ox = min(a.x_bp + a.width_bp, b.x_bp + b.width_bp) - max(a.x_bp, b.x_bp)
            if ox < 14.0 or b.y_bp <= a.y_bp + 2.0:
                continue
            # Check if any compiled word starting inside frame `a` (even overflowing past b.y_bp!) overlaps a word in `b`
            a_zone_top = a.y_bp - 2.0
            a_zone_bot = b.y_bp + 12.0
            band_ws = [
                w
                for w in words
                if float(w["x0"]) >= max(a.x_bp, b.x_bp) - 4.0
                and float(w["x1"]) <= min(a.x_bp + a.width_bp, b.x_bp + b.width_bp) + 4.0
                and a_zone_top <= float(w["top"]) <= a_zone_bot
            ]
            # Look for genuine vertical glyph overlap near b.y_bp
            max_ov = 0.0
            for wi in range(len(band_ws)):
                wa = band_ws[wi]
                for wj in range(wi + 1, len(band_ws)):
                    wb = band_ws[wj]
                    if min(float(wa["x1"]), float(wb["x1"])) - max(float(wa["x0"]), float(wb["x0"])) >= 5.0:
                        ov_y = min(float(wa["bottom"]), float(wb["bottom"])) - max(float(wa["top"]), float(wb["top"]))
                        if ov_y >= 3.0 and abs(min(float(wa["top"]), float(wb["top"])) - b.y_bp) <= 10.0:
                            max_ov = max(max_ov, ov_y)
            if max_ov >= 3.0:
                shift = round(min(15.0, max_ov + 3.0), 2)
                b.y_bp = round(min(pg.height_bp - 24.0, b.y_bp + shift), 2)
                # Cascade slightly to tightly packed following frames if needed so pushing `b` doesn't hit `c`!
                for nxt_k in range(idx_f + 2, len(ordered)):
                    prev_f = ordered[nxt_k - 1]
                    cur_f = ordered[nxt_k]
                    gap = cur_f.y_bp - (prev_f.y_bp + prev_f.height_bp)
                    if gap < 1.5:
                        cur_f.y_bp = round(min(pg.height_bp - 24.0, cur_f.y_bp + shift * 0.75), 2)
                    else:
                        break
                moved = True
        return moved

    # Run 1 quick deterministic overlap-clear pass before entering Critic loop
    any_cleared = any(_auto_clear_vertical_overlaps(i) for i in range(len(cur_ir.pages)))
    if any_cleared:
        best_res, cur_scores, s_inks, r_inks = _compile_and_score(cur_ir)
        actions.append("auto_clear_vertical_overlaps")

    # 3. Per-Page Bounded Harness Loop: Deterministic Verify -> Visual QA Critic -> 300-DPI Zoom -> AST Patch -> Atomic Gate
    page_summaries: list[PageHarnessSummary] = []
    diff_images: list[str] = []
    expected_pages = len(cur_ir.pages)

    for p_idx, pg in enumerate(cur_ir.pages):
        if pg.page_number not in scan_grays or p_idx >= len(best_res.page_images):
            continue
        scan_g = scan_grays[pg.page_number]
        ren_g = cv2.imread(best_res.page_images[p_idx], cv2.IMREAD_GRAYSCALE)
        if ren_g is None:
            continue

        init_lint = verify_page(
            pg,
            Path(best_res.pdf_path),
            p_idx,
            ds,
            scan_g,
            ren_g,
            expected_pages=expected_pages,
            actual_pages=best_res.page_count,
            image_xobjects=best_res.total_image_xobjects,
        )
        init_verdict, three_panel = run_visual_qa_critic(pg, scan_g, ren_g, ds, init_lint, vlm_config)
        _append_trace(
            trace_file,
            {
                "stage": "initial_audit",
                "page": pg.page_number,
                "lint_p0": init_lint.p0_count,
                "lint_p1": init_lint.p1_count,
                "collisions": init_lint.collision_count,
                "style_purity": init_lint.style_purity,
                "critic_grade": init_verdict.overall_grade,
                "critic_p0": init_verdict.p0_count,
                "critic_p1": init_verdict.p1_count,
                "critic_summary": init_verdict.summary,
            },
        )

        cur_lint = init_lint
        cur_verdict = init_verdict
        cur_panel = three_panel
        rounds_done = 0
        total_ops = 0

        if vlm_is_configured(vlm_config):
            assert vlm_config is not None
            for rnd in range(1, max(1, max_rounds) + 1):
                if (
                    cur_lint.p0_count == 0
                    and cur_verdict.p0_count == 0
                    and cur_lint.p1_count <= 1
                    and cur_verdict.p1_count <= 1
                ):
                    break
                rounds_done = rnd
                zoom_strips, zoom_descs = _build_zoom_strips(pg, scan_g, ren_g, cur_lint, cur_verdict, max_strips=4)
                if not zoom_strips:
                    zoom_strips = [cur_panel]
                    zoom_descs = ["Full-page 3-panel inspection"]

                _manifest, alias_to_id, _id_to_alias = build_frame_manifest(pg)
                ops = _propose_ast_patch(pg, ds, cur_lint, cur_verdict, zoom_strips, zoom_descs, vlm_config)
                if not ops:
                    _append_trace(trace_file, {"stage": "patch_empty", "page": pg.page_number, "round": rnd})
                    break

                # Tentatively apply patch on a deep copy; if full batch fails gate, fall back to safe semantic/style ops!
                backup_pg = pg.model_copy(deep=True)
                before_cjk = _count_cjk_on_page(pg)
                before_ps = next((s for s in cur_scores if s.page_number == pg.page_number), None)

                safe_ops = [
                    op_d
                    for op_d in ops
                    if isinstance(op_d, dict)
                    and str(op_d.get("op", "")) in {"set_style_token", "update_text", "update_grid_row", "add_frame"}
                ]
                attempts: list[tuple[str, list[dict[str, Any]]]] = [("full", ops)]
                if safe_ops and len(safe_ops) < len(ops):
                    attempts.append(("safe_subset", safe_ops))

                accepted = False
                last_reason: dict[str, Any] = {}
                for attempt_label, cand_ops in attempts:
                    cur_ir.pages[p_idx] = backup_pg.model_copy(deep=True)
                    pg = cur_ir.pages[p_idx]
                    n_applied = _apply_ast_patch_ops(pg, cand_ops, ds, alias_to_id)
                    if n_applied == 0:
                        continue
                    try:
                        t_res, t_scores, t_si, t_ri = _compile_and_score(cur_ir)
                    except Exception as exc:  # noqa: BLE001
                        last_reason = {"compile_error": str(exc)[:220], "attempt": attempt_label}
                        continue
                    t_ren_g = cv2.imread(t_res.page_images[p_idx], cv2.IMREAD_GRAYSCALE)
                    if t_ren_g is None or t_res.page_count != expected_pages or t_res.total_image_xobjects > 0:
                        last_reason = {"overflow_or_raster": True, "attempt": attempt_label}
                        continue

                    after_lint = verify_page(
                        pg,
                        Path(t_res.pdf_path),
                        p_idx,
                        ds,
                        scan_g,
                        t_ren_g,
                        expected_pages=expected_pages,
                        actual_pages=t_res.page_count,
                        image_xobjects=t_res.total_image_xobjects,
                    )
                    # If the patch introduced a minor vertical prose-wrap overlap, auto-reflow once & re-verify!
                    if after_lint.collision_count > 0:
                        best_res_saved = best_res
                        best_res = t_res
                        if _auto_clear_vertical_overlaps(p_idx):
                            try:
                                t_res, t_scores, t_si, t_ri = _compile_and_score(cur_ir)
                                t_ren_g = cv2.imread(t_res.page_images[p_idx], cv2.IMREAD_GRAYSCALE)
                                if t_ren_g is not None:
                                    after_lint = verify_page(
                                        pg,
                                        Path(t_res.pdf_path),
                                        p_idx,
                                        ds,
                                        scan_g,
                                        t_ren_g,
                                        expected_pages=expected_pages,
                                        actual_pages=t_res.page_count,
                                        image_xobjects=t_res.total_image_xobjects,
                                    )
                            except Exception as exc:  # noqa: BLE001
                                _append_trace(trace_file, {"stage": "auto_clear_error", "page": pg.page_number, "error": str(exc)[:180]})
                        best_res = best_res_saved
                    after_cjk = _count_cjk_on_page(pg)
                    after_ps = next((s for s in t_scores if s.page_number == pg.page_number), None)

                    # Multi-Dimensional Acceptance Gate:
                    # Never let a small pixel-IoU wiggle (e.g. changing Songti->Kaiti or fixing `{x}`->`{x_n}`)
                    # veto a clean semantic/typographic repair that keeps zero new collisions & high layout fidelity!
                    cjk_ok = after_cjk >= max(0, int(0.88 * before_cjk))
                    col_ok = after_lint.collision_count <= cur_lint.collision_count
                    lint_ok = (after_lint.p0_count <= cur_lint.p0_count) or (
                        (after_lint.p0_count * 3 + after_lint.p1_count) < (cur_lint.p0_count * 3 + cur_lint.p1_count)
                    )
                    geo_ok = True
                    if before_ps and after_ps:
                        row_drop = before_ps.row_profile_corr - after_ps.row_profile_corr
                        iou_drop = before_ps.ink_iou - after_ps.ink_iou
                        geo_ok = (row_drop <= 0.12) and (iou_drop <= 0.10)

                    if cjk_ok and col_ok and lint_ok and geo_ok:
                        best_res, cur_scores, s_inks, r_inks = t_res, t_scores, t_si, t_ri
                        ren_g = t_ren_g
                        cur_lint = after_lint
                        total_ops += n_applied
                        cur_verdict, cur_panel = run_visual_qa_critic(pg, scan_g, ren_g, ds, cur_lint, vlm_config)
                        actions.append(
                            f"harness_accept:p{pg.page_number:04d}_r{rnd}_{attempt_label}(ops={n_applied},lintP0={cur_lint.p0_count},critic={cur_verdict.overall_grade}/P0={cur_verdict.p0_count})"
                        )
                        _append_trace(
                            trace_file,
                            {
                                "stage": "patch_accept",
                                "attempt": attempt_label,
                                "page": pg.page_number,
                                "round": rnd,
                                "ops_applied": n_applied,
                                "ops": cand_ops,
                                "lint_p0": cur_lint.p0_count,
                                "lint_p1": cur_lint.p1_count,
                                "collisions": cur_lint.collision_count,
                                "critic_grade": cur_verdict.overall_grade,
                                "critic_p0": cur_verdict.p0_count,
                                "critic_p1": cur_verdict.p1_count,
                                "row_corr": after_ps.row_profile_corr if after_ps else 0.0,
                                "ink_iou": after_ps.ink_iou if after_ps else 0.0,
                            },
                        )
                        accepted = True
                        break
                    last_reason = {
                        "attempt": attempt_label,
                        "cjk_ok": cjk_ok,
                        "col_ok": col_ok,
                        "lint_ok": lint_ok,
                        "geo_ok": geo_ok,
                        "before_row": before_ps.row_profile_corr if before_ps else 0.0,
                        "after_row": after_ps.row_profile_corr if after_ps else 0.0,
                        "before_iou": before_ps.ink_iou if before_ps else 0.0,
                        "after_iou": after_ps.ink_iou if after_ps else 0.0,
                        "before_lint_p0": cur_lint.p0_count,
                        "after_lint_p0": after_lint.p0_count,
                    }

                if not accepted:
                    cur_ir.pages[p_idx] = backup_pg
                    pg = cur_ir.pages[p_idx]
                    _append_trace(
                        trace_file,
                        {"stage": "patch_reject", "page": pg.page_number, "round": rnd, "reason": last_reason},
                    )
                    break

        # Save final 3-panel inspection sheet (`diff-pXXXX.png`)
        diff_p = out / f"diff-p{pg.page_number:04d}.png"
        cv2.imwrite(str(diff_p), cur_panel)
        diff_images.append(str(diff_p))

        fin_ps = next((s for s in cur_scores if s.page_number == pg.page_number), None)
        page_summaries.append(
            PageHarnessSummary(
                page_number=pg.page_number,
                initial_lint_p0=init_lint.p0_count,
                final_lint_p0=cur_lint.p0_count,
                initial_lint_p1=init_lint.p1_count,
                final_lint_p1=cur_lint.p1_count,
                initial_collisions=init_lint.collision_count,
                final_collisions=cur_lint.collision_count,
                initial_critic_grade=init_verdict.overall_grade,
                final_critic_grade=cur_verdict.overall_grade,
                initial_critic_p0=init_verdict.p0_count,
                final_critic_p0=cur_verdict.p0_count,
                final_style_purity=cur_lint.style_purity,
                rounds_executed=rounds_done,
                ops_applied=total_ops,
                row_corr=fin_ps.row_profile_corr if fin_ps else 0.0,
                col_corr=fin_ps.col_profile_corr if fin_ps else 0.0,
                ink_iou=fin_ps.ink_iou if fin_ps else 0.0,
            )
        )

    # Final clean re-compile to guarantee `book.typ` & `book.pdf` on disk match `cur_ir` 100%
    best_res, cur_scores, _si, _ri = _compile_and_score(cur_ir)
    compare_images = _save_compare_images(cur_ir, scan_grays, best_res, out)
    write_json(out / "rich-ir.json", cur_ir.model_dump())

    final_row = float(np.mean([p.row_profile_corr for p in cur_scores])) if cur_scores else 0.0
    final_iou = float(np.mean([p.ink_iou for p in cur_scores])) if cur_scores else 0.0
    overflow = max(0, best_res.page_count - len(cur_ir.pages))

    res_obj = HarnessResult(
        design_system=ds,
        initial_mean_row_corr=round(init_row, 4),
        final_mean_row_corr=round(final_row, 4),
        initial_mean_ink_iou=round(init_iou, 4),
        final_mean_ink_iou=round(final_iou, 4),
        final_overflow_pages=overflow,
        total_lint_p0_before=sum(s.initial_lint_p0 for s in page_summaries),
        total_lint_p0_after=sum(s.final_lint_p0 for s in page_summaries),
        total_critic_p0_before=sum(s.initial_critic_p0 for s in page_summaries),
        total_critic_p0_after=sum(s.final_critic_p0 for s in page_summaries),
        page_summaries=page_summaries,
        page_scores=cur_scores,
        actions=actions,
        compile_result=best_res,
        compare_images=compare_images,
        diff_images=diff_images,
        trace_path=str(trace_file),
        report_path=str(out / "harness_report.json"),
    )
    write_json(out / "harness_report.json", res_obj.model_dump())
    return res_obj
