"""A10.6/A10.7 secondary role typography inversion (running, heading, caption, aside, accent).

Freezes the book-shared body solution (H20) and fits independent secondary components
strictly inside their own frames using optical line-band height, specimen/ONNX face
candidates, debiased ink impression, and halo-safe scope protection. Writes H25.
"""

import sys
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import pdfplumber
import typst

from bookrecon.glyphs.font_catalog import typst_family_name
from bookrecon.ir.region_graph import RegionGraph
from bookrecon.solver.imprint import Impression, ink

from ..a92.render import norm
from ..a92.scan import read, write
from ..a93.render import compile_source, trial
from ..a93.report import inspect
from .faces import candidates as face_candidates
from .inverse import (
    Style,
    _other_char_signature,
    _true_layout_collisions,
    protect_with_halo,
    render,
    slots,
    verify_scope,
)
from .type_evidence import resolve


def measure_line_band_height(gray, scale=1.5):
    """Estimate median single-line ink height (in pt) and band count of a component crop."""
    try:
        pigment, _ = ink(gray)
    except ValueError:
        return None, 0
    support = pigment > 0.25
    rows = support.sum(axis=1)
    if rows.max() < 2:
        return None, 0
    active = (rows >= max(2, 0.025 * rows.max())).astype(np.uint8)
    edges = np.flatnonzero(np.diff(np.r_[0, active, 0]))
    heights = [float(end - y) / scale for y, end in edges.reshape(-1, 2) if end - y >= 4]
    if not heights:
        return None, 0
    return float(median(heights)), len(heights)


def role_multiplier(stream):
    if stream.role == "heading":
        return 1.6 if stream.style == "display" else 1.2
    return 1.0


def eligible_secondary_streams(graph):
    """Return streams eligible for independent role typography fitting."""
    out = []
    for s in graph.composition.streams:
        if s.style in ("formula", "upright", "paired", "spaced") or s.role in ("embedded", "note"):
            continue
        if s.role in ("heading", "caption", "running", "aside") or (
            s.role == "body" and s.style == "accent"
        ):
            out.append(s)
    return out


def _candidate_faces(stream, ids, theme_font, votes, face_report):
    """Collect up to 4 candidate (family, weight) pairs for a secondary component."""
    default_fam = typst_family_name(theme_font)
    base_weight = 700 if stream.style in ("strong", "display") else 400
    seen = []

    def add(fam, weight):
        key = (fam, weight)
        if key not in seen:
            seen.append(key)

    add(default_fam, base_weight)
    if base_weight != 400:
        add(default_fam, 400)
    else:
        add(default_fam, 700)
    if stream.role == "heading":
        # Headings across CJK and Latin books commonly switch script/weight from body prose.
        heiti_bold = resolve("heiti", "bold")
        if heiti_bold:
            add(*heiti_bold)
        add(default_fam, 700)

    # Add top YuzuMarker ONNX script/weight predictions for this component's OCR rows.
    row_votes = [votes[str(i)] for i in ids if str(i) in votes]
    if row_votes:
        script_counts = Counter(v["script_class"] for v in row_votes)
        weight_counts = Counter(v["weight_class"] for v in row_votes)
        top_weight = weight_counts.most_common(1)[0][0] if weight_counts else "regular"
        for script, _ in script_counts.most_common(2):
            for w_label in (top_weight, "regular", "bold"):
                face = resolve(script, w_label)
                if face:
                    add(*face)
                    break

    # Add top specimen strip matches if available for this component's rows.
    if face_report:
        opts = face_candidates(face_report, set(ids))
        for opt in opts[:2]:
            add(opt["family"], opt["weight"])

    return seen[:5]


def fit_secondary_roles(d, face_report=None, *, parent="H20", tag="H25"):
    """Fit secondary role components independently while freezing body typography from `parent`."""
    base_dir = d / parent
    if not (base_dir / "trial.pdf").is_file():
        raise ValueError(f"missing parent trial {parent}")
    graph = RegionGraph.model_validate_json((base_dir / "graph.json").read_text(encoding="utf-8"))
    plan = read(base_dir / "proposal.json")
    search_info = read(base_dir / "search.json")
    data = read(d / "ocr.json")
    theme = read(d / "theme.json")
    votes = read(d / "type-evidence.json") if (d / "type-evidence.json").exists() else {}
    rect = [0, 0, *data["size"]]
    bounds = dict(slots(deepcopy(plan["tree"]), rect, {}))

    body_style = Style(**search_info["selected"])
    body_scope = list(search_info["scope"])
    fixed_styles = dict.fromkeys(body_scope, body_style)

    base_blob = (base_dir / "trial.pdf").read_bytes()
    base_img = render(base_blob)
    base_gray = cv2.cvtColor(base_img, cv2.COLOR_RGB2GRAY)
    scan_gray = cv2.resize(
        cv2.imread(str(d / "scan.png"), 0),
        base_img.shape[1::-1],
        interpolation=cv2.INTER_AREA,
    )
    with pdfplumber.open(BytesIO(base_blob)) as pdf:
        base_chars = pdf.pages[0].chars
        base_text = Counter(norm("".join(c["text"] for c in base_chars)))
        base_collisions = _true_layout_collisions(base_chars)

    plan_by_first = {int(s["frames"][0][1:]): s for s in plan["streams"]}
    compiler = typst.Compiler(root=str(d.resolve()), font_paths=["fonts"])

    chosen_styles = dict(fixed_styles)
    component_reports = []
    modified_firsts = set()

    for stream in eligible_secondary_streams(graph):
        first = stream.order[0]
        p_stream = plan_by_first.get(first)
        if p_stream is None:
            continue
        frame_keys = p_stream["frames"]
        area = [bounds[k] for k in frame_keys if k in bounds]
        if not area:
            continue
        ids = [i for para in p_stream["paragraphs"] for i in para]
        mult = role_multiplier(stream)
        base_pt = float(theme["pt"])
        base_pitch = float(theme["pitch"])
        base_weight = 700 if stream.style in ("strong", "display") else 400
        origin_style = Style(
            pt=base_pt,
            pitch=base_pitch,
            tracking=0.0,
            width=0.0,
            weight=base_weight,
            family=typst_family_name(theme["font"]),
        )

        # Observe this component's scan crop & current rendered crop.
        # Allow vertical registration up to half the component box height so a 1-line
        # title/header/footer centered or bottom-aligned in its frame can still match
        # when unwrapping from 2 lines back to 1 line.
        px_boxes = [[v * 1.5 for v in box] for box in area]
        box_h_px = max((b[3] - b[1] for b in px_boxes), default=0.0)
        obs_em = max(base_pt * mult * 1.5, 0.75 * box_h_px) if len(px_boxes) == 1 else base_pt * mult * 1.5
        try:
            obs = Impression.observe(scan_gray, px_boxes, obs_em)
        except ValueError:
            continue
        base_score = obs.compare(base_gray)["debiased_loss"]

        # Estimate optical size ratio from single-line band heights (handles wrapped 2-line headers!).
        x, y, r, b = [max(0, round(v * 1.5)) for v in area[0]]
        h_scan, bands_scan = measure_line_band_height(scan_gray[y:b, x:r], 1.5)
        h_trial, bands_trial = measure_line_band_height(base_gray[y:b, x:r], 1.5)
        size_candidates = [base_pt]
        if h_scan and h_trial and h_trial > 0:
            ratio = h_scan / h_trial
            if 0.45 <= ratio <= 1.65:
                est = base_pt * ratio
                size_candidates.extend([est, est * 0.94, est * 1.06])
        if bands_scan == 1 and bands_trial > 1:
            # Wrapped header/title: probe optical reductions to test 1-line fit.
            for factor in (0.55, 0.62, 0.70, 0.78, 0.86):
                size_candidates.append(base_pt * factor)

        # Compile one-time control hiding ONLY this component to guard all non-target ink!
        try:
            ctrl_code = compile_source(
                d, plan, True, graph=graph, typography=chosen_styles, mask_streams={first}
            )
            ctrl_blob, ctrl_warn = compiler.compile_with_warnings(ctrl_code.encode())
            control_other = render(ctrl_blob) if not ctrl_warn else None
        except (ValueError, typst.TypstError):
            control_other = None
        other_chars_ref = _other_char_signature(base_chars, area)

        faces = _candidate_faces(stream, ids, theme["font"], votes, face_report)
        probes = []
        best_style = None
        best_loss = base_score
        best_img = base_img
        best_blob = None

        def eval_candidate(
            cand,
            *,
            _first=first,
            _area=area,
            _obs=obs,
            _ctrl=control_other,
            _oref=other_chars_ref,
            _base_img=base_img,
        ):
            try:
                styles_map = chosen_styles | {_first: cand}
                code = compile_source(d, plan, True, graph=graph, typography=styles_map)
                blob, warnings = compiler.compile_with_warnings(code.encode())
                if any("unknown font" in str(w) for w in warnings):
                    return None
                img = render(blob)
                if _ctrl is not None:
                    if protect_with_halo(
                        _base_img,
                        img,
                        _area,
                        _ctrl,
                        halo_px=4,
                        surfaces=graph.surfaces.items(),
                    ):
                        return None
                elif protect_with_halo(_base_img, img, _area, None, halo_px=0):
                    return None
                with pdfplumber.open(BytesIO(blob)) as doc:
                    chars = doc.pages[0].chars
                    if _other_char_signature(chars, _area) != _oref:
                        return None
                    if Counter(norm("".join(c["text"] for c in chars))) != base_text:
                        return None
                    if any(
                        c["x0"] < -0.1
                        or c["top"] < -0.1
                        or c["x1"] > rect[2] + 0.1
                        or c["bottom"] > rect[3] + 0.1
                        for c in chars
                    ):
                        return None
                    if _true_layout_collisions(chars) > base_collisions:
                        return None
                metrics = _obs.compare(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
                return metrics["debiased_loss"], img, blob
            except (ValueError, typst.TypstError):
                return None

        # Stage 1: Probe optical size candidates with base family/weight.
        seen_styles = set()
        for pt_val in size_candidates:
            pt_clamped = max(5.0, min(base_pt * 1.8, pt_val))
            pitch_val = max(pt_clamped * 1.25, base_pitch * (pt_clamped / base_pt))
            cand = replace(origin_style, pt=pt_clamped, pitch=pitch_val)
            if cand in seen_styles:
                continue
            seen_styles.add(cand)
            res = eval_candidate(cand)
            if res is not None:
                loss_val, img, blob = res
                probes.append({"style": asdict(cand), "debiased_loss": loss_val})
                if loss_val < best_loss - 1e-5:
                    best_loss, best_style, best_img, best_blob = loss_val, cand, img, blob

        # Stage 2: Probe candidate families/weights at the best size found so far.
        anchor_pt = best_style.pt if best_style is not None else origin_style.pt
        anchor_pitch = best_style.pitch if best_style is not None else origin_style.pitch
        for fam, weight in faces:
            cand = replace(origin_style, pt=anchor_pt, pitch=anchor_pitch, family=fam, weight=weight)
            if cand in seen_styles:
                continue
            seen_styles.add(cand)
            res = eval_candidate(cand)
            if res is not None:
                loss_val, img, blob = res
                probes.append({"style": asdict(cand), "debiased_loss": loss_val})
                if loss_val < best_loss - 1e-5:
                    best_loss, best_style, best_img, best_blob = loss_val, cand, img, blob

        # Stage 3: Small size + tracking polish around the winning face.
        if best_style is not None:
            for dpt, dtr in (
                (-0.4, 0.0),
                (0.4, 0.0),
                (0.0, -0.25),
                (0.0, 0.25),
                (0.0, 0.5),
            ):
                pt_try = best_style.pt + dpt
                if pt_try <= 4.5 or pt_try >= best_style.pitch:
                    continue
                cand = replace(best_style, pt=pt_try, tracking=best_style.tracking + dtr)
                if cand in seen_styles:
                    continue
                seen_styles.add(cand)
                res = eval_candidate(cand)
                if res is not None:
                    loss_val, img, blob = res
                    probes.append({"style": asdict(cand), "debiased_loss": loss_val})
                    if loss_val < best_loss - 1e-5:
                        best_loss, best_style, best_img, best_blob = loss_val, cand, img, blob

        # Require a meaningful improvement (>= 0.015) before adopting a secondary override.
        adopted = best_style is not None and (base_score - best_loss) >= 0.015
        if adopted and best_blob is not None:
            chosen_styles[first] = best_style
            modified_firsts.add(first)
            base_img = best_img
            base_gray = cv2.cvtColor(base_img, cv2.COLOR_RGB2GRAY)
            with pdfplumber.open(BytesIO(best_blob)) as pdf:
                base_chars = pdf.pages[0].chars
        component_reports.append(
            {
                "first": first,
                "role": stream.role,
                "style": stream.style,
                "scan_band_h_pt": h_scan,
                "trial_band_h_pt": h_trial,
                "scan_bands": bands_scan,
                "trial_bands": bands_trial,
                "before_loss": round(base_score, 5),
                "after_loss": round(best_loss, 5),
                "adopted": adopted,
                "selected": asdict(best_style) if adopted else None,
                "probes": len(probes),
            }
        )

    dest = d / tag
    dest.mkdir()
    write(dest / "graph.json", graph.model_dump())
    write(dest / "proposal.json", plan)
    write(
        dest / "search.json",
        {
            "parent": parent,
            "body_scope": body_scope,
            "selected": asdict(body_style),
            "scope": sorted(set(body_scope) | modified_firsts),
            "secondary_overrides": {
                str(k): asdict(chosen_styles[k]) for k in sorted(modified_firsts)
            },
            "components": component_reports,
        },
    )
    write(dest / "report.json", trial(dest, graph=graph, typography=chosen_styles))
    write(dest / "checks.json", inspect(dest))
    if modified_firsts:
        verify_scope(base_dir, dest, data["size"], modified_firsts)
    return {
        "sample": int(d.name) if d.name.isdigit() else d.name,
        "modified": sorted(modified_firsts),
        "components": component_reports,
    }


def run(root, faces=None, *, parent="H20", tag="H25"):
    results = []
    for i, _ in enumerate(read(root / "split.json")):
        d = root / str(i)
        face_report = read(faces / str(i) / "faces.json") if faces is not None else None
        res = fit_secondary_roles(d, face_report, parent=parent, tag=tag)
        results.append(res)
        print(i, "modified secondary:", res["modified"], flush=True)
    write(root / f"roles-{tag}.json", results)
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1])
    faces = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    run(root, faces)
