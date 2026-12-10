"""Analysis-by-Synthesis Direct Render-and-Compare Font & Size Inference (`abs_font.py`).

Replaces brittle hand-crafted stroke-threshold heuristics (`fill >= 1.25`, `ob >= 0.575`,
keyword lead-in regexes) with direct 2D FreeType stamp render-and-compare against the scanned
page's continuous ink density field:
  1. Self-calibrates the page's global scanner ink-gain factor `gamma` on body CJK glyphs so
     heavy/light scans have ZERO false-bold bias.
  2. Evaluates EVERY CJK glyph in the book's actual embedded OpenType fonts (`body`, `heading_reg`,
     `heading_bold`, `secondary`/Kaiti, `fangsong`) using combined shape-cosine + mass-calibrated Dice.
  3. Solves a clean multi-state Font-Switching Viterbi DP along every line (with reduced switch
     cost across spaces/colons/punctuation), automatically recovering BOTH whole-line typefaces
     AND arbitrary inline bold/Heiti/Kaiti lead-ins (`证明`, `例1`, `解`, `定义 4.3`, `使用注意：`,
     or ANY unseen publisher style) with ZERO hardcoded keywords!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..glyphs.atlas import _is_cjk_ideograph

_BOUNDARY_CHARS = frozenset(" \t　:：.。，,;；()（）[]【】")


@dataclass(frozen=True)
class FontState:
    idx: int
    role: str
    bold: bool
    font_id: str
    path: str
    face_index: int
    faux_bold: bool


def _collect_distinct_cjk_states(bank: Any) -> list[FontState]:
    """Build deduplicated candidate CJK `(role, bold)` font states from `NativeFontBank`."""
    candidates = [
        ("body", False, "body_cjk"),
        ("heading", False, "heading_cjk"),
        ("heading", True, "heading_cjk_bold"),
        ("secondary", False, "secondary_cjk"),
        ("fangsong", False, "fangsong_cjk"),
    ]
    states: list[FontState] = []
    seen_sig: set[tuple[str, int, bool]] = set()
    for role, bold, pref_fid in candidates:
        fid = pref_fid if pref_fid in bank.entries else None
        if fid is None and role == "heading" and bold and "heading_cjk" in bank.entries:
            fid = "heading_cjk"
        if fid is None:
            continue
        ent = bank.entries[fid]
        faux_b = bool(bold and not ent.is_bold_face)
        sig = (ent.spec.path, ent.spec.face_index, faux_b or (bold and ent.is_bold_face))
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        states.append(
            FontState(
                idx=len(states),
                role=role,
                bold=bold,
                font_id=fid,
                path=ent.spec.path,
                face_index=ent.spec.face_index,
                faux_bold=faux_b,
            )
        )
    return states


def _stamp_match_score(
    st_arr: np.ndarray,
    ox_px: int,
    oy_px: int,
    ink_dens: np.ndarray,
    gx_px: int,
    yb_px: int,
    gain_gamma: float,
) -> float:
    """Compute best shape-cosine + gain-calibrated Dice over a 3x3 subpixel neighborhood."""
    sh, sw = ink_dens.shape[:2]
    gh, gw = st_arr.shape
    st_norm = float(np.sqrt(np.sum(st_arr * st_arr))) + 1e-6
    # Scale stamp expected ink mass by page scanner gain `gamma` so dark scans never bias toward bold!
    st_mass = float(np.sum(st_arr)) * gain_gamma + 1e-6

    best = -1.0
    for dy in (-1, 0, 1):
        y0 = yb_px + oy_px + dy
        if y0 < 0 or y0 + gh > sh:
            continue
        for dx in (-1, 0, 1):
            x0 = gx_px + ox_px + dx
            if x0 < 0 or x0 + gw > sw:
                continue
            roi = ink_dens[y0 : y0 + gh, x0 : x0 + gw]
            roi_norm = float(np.sqrt(np.sum(roi * roi))) + 1e-6
            roi_mass = float(np.sum(roi)) + 1e-6
            dot = float(np.sum(st_arr * roi))
            cos_sim = dot / (st_norm * roi_norm)
            # Soft gain-calibrated mass similarity (penalizes both too-thin and too-thick outlines!)
            mass_ratio = min(st_mass, roi_mass) / max(st_mass, roi_mass)
            dice_like = (2.0 * dot * min(1.0, gain_gamma)) / (st_mass + roi_mass)
            sc = 0.56 * cos_sim + 0.24 * mass_ratio + 0.20 * min(1.0, dice_like)
            best = max(best, sc)
    return best


def estimate_page_ink_gain(
    aligned_lines: list[tuple[Any, list[Any], float]],
    ink_dens: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    bank: Any,
    render_stamp_fn: Any,
) -> float:
    """Self-calibrate page scanner ink-mass gain `gamma = median(scan_mass / body_stamp_mass)`."""
    if "body_cjk" not in bank.entries:
        return 1.0
    ent = bank.entries["body_cjk"]
    sh, sw = ink_dens.shape[:2]
    sx = sw / max(pw_bp, 1.0)
    sy = sh / max(ph_bp, 1.0)
    ratios: list[float] = []

    for ln, toks, y_base in aligned_lines:
        if ln.kind != "text" or ln.font_role == "mono":
            continue
        # Only sample mid-page prose-length lines for unbiased body gain
        if ln.y0_bp < 0.09 * ph_bp or ln.y0_bp > 0.90 * ph_bp:
            continue
        cjk_toks = [t for t in toks if t.kind == "glyph" and _is_cjk_ideograph(t.char)]
        if len(cjk_toks) < 10:
            continue
        yb_px = round(y_base * sy)
        for tok in cjk_toks[::2]:
            sz_px = max(8, round(tok.size_pt * sy))
            st = render_stamp_fn(ent.spec.path, ent.spec.face_index, sz_px, tok.char, faux_bold=False)
            if st is None:
                continue
            st_arr, ox_px, oy_px = st
            gh, gw = st_arr.shape
            x0 = round(tok.x_bp * sx) + ox_px
            y0 = yb_px + oy_px
            if 0 <= y0 and y0 + gh <= sh and 0 <= x0 and x0 + gw <= sw:
                sm = float(np.sum(st_arr))
                rm = float(np.sum(ink_dens[y0 : y0 + gh, x0 : x0 + gw]))
                if sm > 4.0 and rm > 2.0:
                    ratios.append(rm / sm)
            if len(ratios) >= 90:
                break
        if len(ratios) >= 90:
            break

    if len(ratios) < 8:
        return 1.0
    # Use 42nd percentile (slightly below median) so occasional bold/heading lines don't inflate body gain
    gamma = float(np.percentile(ratios, 42))
    return max(0.62, min(1.55, gamma))


def infer_line_fonts_analysis_by_synthesis(
    ln: Any,
    toks: list[Any],
    y_base: float,
    ink_dens: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    bank: Any,
    states: list[FontState],
    gain_gamma: float,
    render_stamp_fn: Any,
) -> bool:
    """Run direct render-and-compare 5-state Font-Switching Viterbi DP on ONE aligned line.

    Mutates token `(role, bold, font_id, glyph)` in-place when direct pixel evidence prefers
    a different font state (whole-line OR inline prefix/run!). Returns True if any token changed.
    """
    if len(states) < 2 or ln.kind != "text" or ln.font_role == "mono":
        return False
    # L4 Stylesheet discipline: locked structural roles (`header`, `footnote`, `mono`, `heading_1`,
    # `heading_2`, `caption`) obey BookStyleSheet strictly — NEVER randomly flip them per-line!
    sid = str(getattr(ln, "style_id", "body") or "body")
    if sid in ("header", "footnote", "mono", "heading_1", "heading_2", "caption"):
        return False
    # Do not overwrite header/footer bands (`< 8.5%` or `> 91.5%` page height)
    if ln.y0_bp < 0.085 * ph_bp or ln.y0_bp > 0.915 * ph_bp:
        return False

    cjk_indices = [
        i
        for i, t in enumerate(toks)
        if t.kind == "glyph" and t.glyph is not None and _is_cjk_ideograph(t.char) and not t.superscript
    ]
    if not cjk_indices:
        return False

    sh, sw = ink_dens.shape[:2]
    sx = sw / max(pw_bp, 1.0)
    sy = sh / max(ph_bp, 1.0)
    yb_px = round(y_base * sy)
    n_c = len(cjk_indices)
    n_s = len(states)

    # Prior bias: slight conservative preference for `body` (state 0) so ambiguous noise stays body;
    # slightly lower threshold for `heading_bold` on large titles.
    state_bias = np.zeros(n_s, dtype=np.float64)
    for s in states:
        if s.role == "body":
            state_bias[s.idx] = 0.018
        elif s.role == "secondary":
            state_bias[s.idx] = -0.006
        elif s.role == "fangsong":
            state_bias[s.idx] = -0.012
        elif s.role == "heading" and s.bold:
            state_bias[s.idx] = -0.004
        else:
            state_bias[s.idx] = -0.008

    # 1. Compute direct pixel-match unary matrix `U[c_i, s_i]` by rendering each character in EVERY candidate font!
    unary = np.zeros((n_c, n_s), dtype=np.float64)
    valid_chars = 0
    for c_i, ti in enumerate(cjk_indices):
        tok = toks[ti]
        gx_px = round(tok.x_bp * sx)
        sz_px = max(8, round(tok.size_pt * sy))
        scores_s = np.full(n_s, -1.0, dtype=np.float64)
        for s in states:
            if ord(tok.char) not in bank.entries[s.font_id].cmap:
                scores_s[s.idx] = -0.5
                continue
            st = render_stamp_fn(s.path, s.face_index, sz_px, tok.char, faux_bold=s.faux_bold)
            if st is None:
                scores_s[s.idx] = -0.5
                continue
            scores_s[s.idx] = _stamp_match_score(st[0], st[1], st[2], ink_dens, gx_px, yb_px, gain_gamma)
        if np.max(scores_s) > 0.20:
            valid_chars += 1
            unary[c_i, :] = scores_s + state_bias
        else:
            # Weak/occluded char: neutral score so neighbor spring carries state smoothly
            unary[c_i, :] = state_bias

    if valid_chars == 0:
        return False

    # 2. Solve Multi-State Font-Switching Viterbi DP!
    #    Switch penalty is strong mid-word (`0.22`), and softer across explicit space/colon/bracket
    #    boundaries (`0.085`) so genuine inline bold lead-ins (`证明`, `例1`, `解`, `使用注意：`,
    #    `【要点提示】`) switch cleanly right at the typographic boundary!
    dp = np.full((n_c, n_s), -1e9, dtype=np.float64)
    back = np.zeros((n_c, n_s), dtype=np.int32)
    dp[0, :] = unary[0, :]

    for c_i in range(1, n_c):
        ti_prev = cjk_indices[c_i - 1]
        ti_cur = cjk_indices[c_i]
        # Check if there is a space, math token, colon, bracket, or wide horizontal gap between prev and cur CJK!
        has_boundary = False
        if ti_cur > ti_prev + 1:
            for mid_i in range(ti_prev + 1, ti_cur):
                mt = toks[mid_i]
                if mt.kind in ("space", "math") or (mt.kind == "glyph" and mt.char in _BOUNDARY_CHARS):
                    has_boundary = True
                    break
        if not has_boundary:
            dx_gap = toks[ti_cur].x_bp - (toks[ti_prev].x_bp + toks[ti_prev].advance_bp)
            if dx_gap >= 0.42 * toks[ti_prev].size_pt or toks[ti_prev].char in "：:】》」":
                has_boundary = True

        # Lower penalty for switching right after a short lead-in prefix (first 1..7 CJK chars of line)
        if has_boundary and c_i <= 7:
            sw_pen = 0.065
        elif has_boundary:
            sw_pen = 0.13
        else:
            sw_pen = 0.24

        pen_mat = np.full((n_s, n_s), sw_pen, dtype=np.float64)
        np.fill_diagonal(pen_mat, 0.0)
        trans = dp[c_i - 1, :, None] - pen_mat
        best_prev = np.argmax(trans, axis=0)
        dp[c_i, :] = unary[c_i, :] + trans[best_prev, np.arange(n_s)]
        back[c_i, :] = best_prev

    opt_states = [0] * n_c
    opt_states[n_c - 1] = int(np.argmax(dp[n_c - 1, :]))
    for c_i in range(n_c - 1, 0, -1):
        opt_states[c_i - 1] = int(back[c_i, opt_states[c_i]])

    # L4 Stylesheet discipline on `body` lines:
    # Suppress isolated 1-char font flickers while preserving genuine multi-char inline emphasis/runs
    # (whether lead-in labels or mid-line emphasized terms/quotes) when backed by a clear score margin!
    all_same = all(s == opt_states[0] for s in opt_states)
    body_idx = next((s.idx for s in states if s.role == "body"), 0)
    if not all_same:
        c_i = 0
        while c_i < n_c:
            st = opt_states[c_i]
            c_j = c_i
            while c_j + 1 < n_c and opt_states[c_j + 1] == st:
                c_j += 1
            run_len = c_j - c_i + 1
            if st != body_idx:
                mean_margin = float(np.mean(unary[c_i : c_j + 1, st] - unary[c_i : c_j + 1, body_idx]))
                # Allow 1-char switch only at line start (e.g. single-char lead-in) with strong margin;
                # allow mid-line switches when >= 2 consecutive chars clearly beat body by >= 0.04.
                keep_run = (c_i == 0 and mean_margin >= 0.03) or (run_len >= 2 and mean_margin >= 0.04)
                if not keep_run:
                    for k_r in range(c_i, c_j + 1):
                        opt_states[k_r] = body_idx
            c_i = c_j + 1
    elif opt_states[0] != body_idx:
        # Require a clear margin (>= +0.035 mean score over `body`) before promoting an entire prose line!
        mean_win = float(np.mean(unary[:, opt_states[0]]))
        mean_body = float(np.mean(unary[:, body_idx]))
        if mean_win - mean_body < 0.035:
            opt_states = [body_idx] * n_c

    # 3. Propagate inferred CJK font states to adjacent punctuation/digits/Latin tokens & re-shape cleanly!
    changed = False
    # Map every token index to its nearest CJK token's inferred state
    tok_state: list[FontState] = [states[opt_states[0]]] * len(toks)
    cjk_pos_to_state = {cjk_indices[i]: states[opt_states[i]] for i in range(n_c)}
    cur_st = states[opt_states[0]]
    for ti in range(len(toks)):
        if ti in cjk_pos_to_state:
            cur_st = cjk_pos_to_state[ti]
        tok_state[ti] = cur_st

    # Apply new `(role, bold)` and re-shape ONLY tokens whose `(role, bold)` actually changed!
    for ti, tok in enumerate(toks):
        if tok.kind != "glyph" or tok.glyph is None:
            continue
        st = tok_state[ti]
        if tok.role != st.role or tok.bold != st.bold:
            sh_new = bank.shape_char(tok.char, st.role, st.bold, tok.size_pt)
            if sh_new is not None:
                tok.role = st.role
                tok.bold = st.bold
                tok.font_id, tok.glyph = sh_new
                changed = True

    # Update line-level dominant role/bold metadata cleanly
    if all(s == opt_states[0] for s in opt_states):
        dom = states[opt_states[0]]
        ln.font_role = dom.role
        ln.bold = dom.bold

    return changed
