"""A10.4–A10.7. Shared multi-start, multi-paragraph optical and Pareto search across Typst breaks."""

import sys
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import cv2
import typst

from bookrecon.glyphs.font_catalog import typst_family_name
from bookrecon.solver.imprint import Impression
from bookrecon.solver.paragraph_optics import ParagraphOptics

from ..a92.render import norm
from ..a92.scan import read, write
from .faces import candidates
from .inverse import Page, slots, verify_scope
from .optical_fit import multi_frame_corrections
from .type_evidence import resolve


def topology(chars):
    """Signature only for adaptive sampling, not matched against OCR breaks."""
    boundaries = []
    n = 0
    prior = None
    for c in chars:
        if prior and (
            abs(c["bottom"] - prior["bottom"]) > c["size"] / 2
            or c["x0"] < prior["x0"] - c["size"] / 2
        ):
            boundaries.append(n)
        n += len(norm(c["text"]))
        prior = c
    return boundaries


def _frame_tail_symbols(chars, box, pitch_pt):
    """Estimate last-line symbol counts for paragraphs rendered inside `box`."""
    x, y, r, b = box
    inside = [
        c
        for c in chars
        if x - 2 <= (c["x0"] + c["x1"]) / 2 <= r + 2
        and y - 2 <= (c["top"] + c["bottom"]) / 2 <= b + 2
    ]
    if not inside:
        return []
    lines = []
    cur = []
    prev = None
    for c in inside:
        if prev is not None and (
            abs(c["bottom"] - prev["bottom"]) > max(c["size"], pitch_pt) * 0.45
            or c["x0"] < prev["x0"] - c["size"] * 0.5
        ):
            lines.append(cur)
            cur = []
        cur.append(c)
        prev = c
    if cur:
        lines.append(cur)
    if len(lines) < 3:
        return []
    # Return the character count of the final line as tail symbol estimate for single-par frames.
    return [sum(len(norm(c["text"])) for c in lines[-1])]


def _script_family_tag(family):
    low = (family or "").casefold()
    if any(k in low for k in ("fangsong", "fang")):
        return "fangsong"
    if any(k in low for k in ("kai", "文楷")):
        return "kaiti"
    if any(k in low for k in ("sans", "hei", "pingfang", "yahei", "heros")):
        return "heiti"
    if any(k in low for k in ("serif", "song", "termes", "stix", "libertinus", "zhisong")):
        return "songti"
    return "other"


class JointPage(Page):
    def __init__(self, d):
        super().__init__(d)
        self.compiler = typst.Compiler(root=str(d.resolve()), font_paths=["fonts"])
        self.folder = d / "probes"
        self.folder.mkdir()
        self.probe_pdfs = {}
        self.probe_optics = {}
        self.stream_indented = {}
        stream_style_by_first = {
            s.order[0]: s.style for s in self.graph.composition.streams
        }
        for frame_key, first_id in self.frames.items():
            self.stream_indented[frame_key] = stream_style_by_first.get(first_id) == "indented"

        # Determine which active frames actually change width when Style.width != 0.
        test_boxes = dict(
            slots(deepcopy(self.plan["tree"]), self.rect, dict.fromkeys(self.frames, 1.0))
        )
        self.width_responsive_frames = {
            k
            for k in self.frames
            if abs((test_boxes[k][2] - test_boxes[k][0]) - (self.bounds[k][2] - self.bounds[k][0]))
            > 0.05
        }

        # Pre-measure multi-paragraph BlockOptics on every active body frame of the scan.
        self.scan_optics = {}
        for k in self.frames:
            x, y, r, b = [round(v * 1.5) for v in self.bounds[k]]
            crop = self.scan[max(0, y) : b, max(0, x) : r]
            if not crop.size:
                continue
            try:
                self.scan_optics[k] = ParagraphOptics.measure_block(
                    crop, 1.5, self.origin.pitch
                )
            except ValueError:
                continue

        # Refresh baseline trial optics cleanly on the initial render.
        self.start_optics = self._measure_trial_optics(self.before, None, self.bounds)
        self.frame_width_bias = {}
        for k, scan_blk in self.scan_optics.items():
            box_w = max(1.0, self.bounds[k][2] - self.bounds[k][0])
            if (
                k not in self.width_responsive_frames
                or scan_blk.wrap_shifted
                or scan_blk.justified_ratio < 0.50
                or scan_blk.body_width < 0.72 * box_w
            ):
                continue
            start_entry = self.start_optics.get(k)
            if start_entry is None:
                continue
            start_blk, _ = start_entry
            delta = scan_blk.body_width - start_blk.body_width
            limit = 2.5 * self.origin.pt
            self.frame_width_bias[k] = max(-limit, min(limit, delta))
        # Relative per-frame container offsets set at book-group level in solve() so
        # per-page partition() padding differences do not distort shared book typography.
        self.frame_width_offsets = {}

    def program(self, style):
        plan = deepcopy(self.plan)
        if abs(style.width) > 1e-6 and self.frame_width_offsets:
            extras = {
                k: style.width + self.frame_width_offsets.get(k, 0.0) for k in self.frames
            }
        else:
            extras = dict.fromkeys(self.frames, style.width)
        boxes = dict(slots(plan["tree"], self.rect, extras))
        return plan, boxes, self.fixed | dict.fromkeys(self.active, style)

    def _measure_trial_optics(self, image_rgb, chars, boxes):
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        out = {}
        for k in self.scan_optics:
            box = boxes.get(k, self.bounds[k])
            x, y, r, b = [round(v * 1.5) for v in box]
            crop = gray[max(0, y) : b, max(0, x) : r]
            if not crop.size:
                continue
            try:
                blk = ParagraphOptics.measure_block(crop, 1.5, self.origin.pitch)
            except ValueError:
                continue
            tails = (
                _frame_tail_symbols(chars, box, self.origin.pitch)
                if chars is not None and len(blk.paragraphs) == 1
                else []
            )
            out[k] = (blk, tails)
        return out

    def compile_probe(self, code, event):
        idx = len(self.history)
        stem = self.folder / str(idx)
        stem.with_suffix(".typ").write_text(code, encoding="utf-8")
        blob, warnings = self.compiler.compile_with_warnings(code.encode())
        stem.with_suffix(".pdf").write_bytes(blob)
        event["warnings"] = list(map(str, warnings))
        event["probe_index"] = idx
        self._last_blob = blob
        return blob, warnings

    def _reading_order_sequence(self, chars):
        """Extract normalized text in semantic stream-frame reading order.

        For single-frame streams this equals PDF execution order; for multi-column
        or multi-frame streams (e.g. text flowing across columns around an image),
        valid reflow across frames preserves true reading order even when Typst
        emits grid cells row-by-row.
        """
        multi_frame = any(len(s["frames"]) > 1 for s in self.plan["streams"])
        if not multi_frame:
            return norm("".join(c["text"] for c in chars))
        buckets = defaultdict(list)
        unassigned = []
        ordered_keys = [k for s in self.plan["streams"] for k in s["frames"] if k in self.bounds]
        for c in chars:
            cx = (c["x0"] + c["x1"]) / 2
            cy = (c["top"] + c["bottom"]) / 2
            placed = False
            for k in ordered_keys:
                x, y, r, b = self.bounds[k]
                if x - 1.5 <= cx <= r + 1.5 and y - 1.5 <= cy <= b + 1.5:
                    buckets[k].append(c["text"])
                    placed = True
                    break
            if not placed:
                unassigned.append(c["text"])
        return norm(
            "".join("".join(buckets[k]) for k in ordered_keys) + "".join(unassigned)
        )

    def score(self, image, chars, area):
        sequence = self._reading_order_sequence(chars)
        if not hasattr(self, "observation"):
            self.sequence = sequence
            self.observation = Impression.observe(
                self.scan, [[v * 1.5 for v in box] for box in area], self.origin.pt * 1.5
            )
        if self.sequence != sequence:
            raise ValueError("execution order or content changed")
        imprint = self.observation.compare(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
        boxes = getattr(self, "_current_boxes", self.bounds)
        self._last_trial_optics = (
            self._measure_trial_optics(image, chars, boxes)
            if hasattr(self, "scan_optics")
            else {}
        )
        return imprint | {
            "breaks": topology(chars),
            "fonts": sorted({c["fontname"].split("+")[-1] for c in chars}),
        }

    def evaluate(self, blob, boxes):
        self._current_boxes = boxes
        return super().evaluate(blob, boxes)

    def test_debiased(self, style):
        """Evaluate a style returning debiased_loss while keeping strict content/scope/collision guards."""
        score = self.test(style, strict_per_page=False)
        event = self.history[-1]
        if score is None:
            return None
        if hasattr(self, "_last_blob"):
            self.probe_pdfs[style] = self._last_blob
        if hasattr(self, "_last_trial_optics"):
            self.probe_optics[style] = self._last_trial_optics
        return event.get("debiased_loss", event["loss"])

    def optical_observations_for(self, style):
        """Build multi_frame_corrections inputs from cached scan/trial BlockOptics for `style`."""
        trial_map = self.probe_optics.get(style)
        if not trial_map:
            return []
        obs = []
        for k, scan_blk in self.scan_optics.items():
            if k not in trial_map:
                continue
            trial_blk, tails = trial_map[k]
            box_w = max(1.0, self.bounds[k][2] - self.bounds[k][0])
            obs.append(
                {
                    "frame": k,
                    "scan": scan_blk,
                    "trial": trial_blk,
                    "responds_to_width": k in self.width_responsive_frames,
                    "width_fill_ratio": scan_blk.body_width / box_w,
                    "indented_style": self.stream_indented.get(k, False),
                    "tail_symbols": tails,
                    # On real scans with unknown scanner dot gain, avoid blind area-scaling jumps
                    # unless height also supports a size shift.
                    "allow_area_scale": False,
                }
            )
        return obs


def starts(pages, reports, preferred=()):
    """Generate family-diverse typography starts including calibrated ballot & ONNX candidates."""
    base = pages[0].origin
    default_family = typst_family_name(pages[0].family)
    observations = defaultdict(list)
    for p in pages:
        for option in candidates(reports[int(p.d.name)], set(p.ids)):
            observations[option["family"], option["weight"]].append(option)

    def emit_face(family, weight):
        face = replace(base, family=family, weight=weight)
        yield face
        votes = observations.get((family, weight))
        if not votes:
            return
        size = median(v["pt_from_ink"] for v in votes)
        tracking = median(v["tracking_estimate"] for v in votes)
        if (
            abs(size - base.pt) < 0.18 * base.pt
            and abs(tracking) < 0.16 * base.pt
            and 4.0 < size < base.pitch * 0.99
        ):
            yield replace(face, pt=size, tracking=tracking)
            yield replace(face, pt=size)

    yield base

    # 1. Ballot winners get FULL calibrated starts (pt_from_ink + tracking), not just bare default pt!
    seen_keys = set()
    for opt in preferred:
        key = (opt["family"], opt["weight"])
        if key not in seen_keys:
            seen_keys.add(key)
            yield from emit_face(*key)

    # 2. Ensure the book's default family is explored across natural weights (400, 500, 600)
    # when available in specimen reports, compensating for scanner stroke thickening.
    for weight in (400, 500, 600):
        key = (default_family, weight)
        if key in observations and key not in seen_keys:
            seen_keys.add(key)
            yield from emit_face(*key)

    # 3. Family-diverse starts from specimen strip_shape: pick the best weight per DISTINCT family
    # so multiple weights of one family (e.g. Sans 500 & 700) cannot crowd out Serif/FangSong!
    def rank(key):
        votes = observations[key]
        return -len(votes), median(v["shape"] for v in votes), key

    by_family = {}
    for family, weight in sorted(observations, key=rank):
        if family not in by_family:
            by_family[family] = (family, weight)
    for family, weight in list(by_family.values())[:4]:
        key = (family, weight)
        if key not in seen_keys:
            seen_keys.add(key)
            yield from emit_face(family, weight)

    # 4. Also add top ONNX YuzuMarker script families if not already represented.
    onnx_scripts = Counter(v["script_class"] for p in pages for v in p.votes)
    for script, count in onnx_scripts.most_common(2):
        if count < 2:
            continue
        face = resolve(script, "regular")
        if face and face not in seen_keys:
            seen_keys.add(face)
            yield from emit_face(*face)


def search(
    origin,
    seeds,
    evaluate,
    budget=96,
    pitch=None,
    *,
    propose_optics=None,
    family_diverse=False,
    priority_families=(),
):
    """Explore several basins, bisect observed changes and retain per-face challengers.

    evaluate returns (per-page costs, per-page break signatures, admissible).
    Unsafe trials may delimit a capacity transition but cannot win.
    """
    seen = {}

    def probe(s):
        if s not in seen and len(seen) < budget:
            seen[s] = evaluate(s)
        return seen.get(s)

    def loss(s):
        return sum(seen[s][0])

    def ranked():
        return sorted((s for s, r in seen.items() if r[2]), key=loss)

    for s in dict.fromkeys([origin, *seeds]):
        probe(s)
        if pitch and pitch > s.pt:
            probe(replace(s, pitch=pitch))
    if not ranked():
        raise ValueError("no reproducible baseline")

    def diverse_faces():
        options = {}
        for s in sorted(seen, key=loss):
            if seen[s][0] and all(x < float("inf") for x in seen[s][0]):
                options.setdefault((s.family, s.weight), s)
        return list(options.values())

    priority_set = set(priority_families)

    def diverse_families(limit=4):
        """Return best candidate per distinct font family, guaranteeing priority families first."""
        by_fam = {}
        for s in sorted(seen, key=loss):
            if seen[s][0] and all(x < float("inf") for x in seen[s][0]):
                fam = s.family or "__default__"
                by_fam.setdefault(fam, s)
        chosen = []
        # Always include evidence-backed priority families (default, ballot winner, top ONNX)
        # before filling remaining slots by raw unoptimized loss.
        for fam in priority_families:
            if fam in by_fam and by_fam[fam] not in chosen and len(chosen) < limit:
                chosen.append(by_fam[fam])
        for fam, s in by_fam.items():
            if len(chosen) >= limit:
                break
            if fam not in priority_set and s not in chosen:
                chosen.append(s)
        # Also include top distinct-weight challenger of the leading family if budget allows.
        for s in diverse_faces():
            if len(chosen) >= limit + 1:
                break
            if s not in chosen:
                chosen.append(s)
        return chosen

    def apply_optics(base, max_proposals=6):
        if propose_optics is None:
            return
        emitted = 0
        for proposal in propose_optics(base):
            if emitted >= max_proposals or len(seen) >= budget:
                break
            if proposal not in seen:
                probe(proposal)
                emitted += 1

    def sweep(base, step):
        for attr, delta in (
            ("width", 0.85 * origin.pt),
            ("tracking", 0.035 * origin.pt),
            ("pitch", 0.04 * origin.pitch),
            ("indent", 0.5),
        ):
            for sign in (-1, 1):
                value = getattr(base, attr) + sign * delta * step
                if attr == "indent" and not 0 <= value <= 4:
                    continue
                if attr == "pitch" and value <= base.pt:
                    continue
                trial = replace(base, **{attr: value})
                result = probe(trial)
                if result and attr in ("width", "tracking") and result[1] != seen[base][1]:
                    probe(replace(base, **{attr: (value + getattr(base, attr)) / 2}))
        for sign in (-1, 1):
            change = sign * 0.035 * origin.pt * step
            if base.pt + change >= base.pitch or base.pt + change <= 4.0:
                continue
            for compensation in (0, 1):
                probe(
                    replace(
                        base, pt=base.pt + change, tracking=base.tracking - compensation * change
                    )
                )

    if family_diverse:
        # Phase 1: Give EVERY distinct font family its own optical jump BEFORE coarse sweeps,
        # so no face is judged at an uncalibrated font size/width/pitch!
        for s in diverse_families(4):
            apply_optics(s, max_proposals=5)
        # Phase 2: Give top distinct families their own coarse geometry sweeps.
        for step in (1, 0.5):
            if len(seen) >= budget:
                break
            for s in diverse_families(3 if step == 1 else 2):
                if len(seen) >= budget:
                    break
                sweep(s, step)
                apply_optics(s, max_proposals=3)
        # Phase 3: Fine refinement on the top 2 distinct families (preserving Pareto challengers).
        for step in (0.25, 0.125, 0.0625):
            if len(seen) >= budget:
                break
            targets = diverse_families(2) if step == 0.25 else [ranked()[0]]
            for s in targets:
                if len(seen) >= budget:
                    break
                sweep(s, step)
            apply_optics(ranked()[0], max_proposals=3)
    else:
        for step in (1, 0.5):
            for s in diverse_faces()[:2]:
                sweep(s, step)
        for step in (0.25, 0.125, 0.0625):
            if len(seen) >= budget:
                break
            sweep(ranked()[0], step)

    winner = ranked()[0]
    return winner, {
        "probes": len(seen),
        "admissible": len(ranked()),
        "topologies": len({str(v[1]) for v in seen.values()}),
        "alternatives": [
            {"style": asdict(s), "loss": loss(s), "admissible": seen[s][2]}
            for s in diverse_faces()
        ],
    }


def _build_pareto_archive(pages, reports, evaluated, preferred):
    """Assemble per-(family, weight) Pareto summary with independent font & optical evidence."""
    default_family = typst_family_name(pages[0].family)
    strip_scores = {}
    for p in pages:
        for opt in candidates(reports[int(p.d.name)], set(p.ids)):
            strip_scores.setdefault((opt["family"], opt["weight"]), []).append(opt["shape"])
    onnx_votes = Counter(v["script_class"] for p in pages for v in p.votes)
    onnx_total = sum(onnx_votes.values())
    ballot_keys = {(o["family"], o["weight"]) for o in preferred}

    best_by_face = {}
    for style, info in evaluated.items():
        if not info["admissible"]:
            continue
        fam = style.family or default_family
        key = (fam, style.weight)
        prev = best_by_face.get(key)
        if prev is None or info["debiased_sum"] < prev["debiased_sum"]:
            best_by_face[key] = info | {"style_obj": style, "resolved_family": fam}

    archive = []
    for (fam, weight), info in sorted(best_by_face.items(), key=lambda kv: kv[1]["debiased_sum"]):
        tag = _script_family_tag(fam)
        onnx_agree = round(onnx_votes.get(tag, 0) / onnx_total, 3) if onnx_total else None
        shapes = strip_scores.get((fam, weight))
        archive.append(
            {
                "family": fam,
                "weight": weight,
                "style": asdict(info["style_obj"]),
                "debiased_loss": round(info["debiased_sum"], 5),
                "geometry_loss": round(info["geometry_sum"], 5),
                "raw_loss": round(info["raw_sum"], 5),
                "density_ratio": round(info["density_ratio"], 4),
                "edge_sim": round(info["edge_sim"], 4),
                "strip_shape": round(median(shapes), 4) if shapes else None,
                "onnx_script_agreement": onnx_agree,
                "ballot_selected": (fam, weight) in ballot_keys,
                "embedded_fonts": info["embedded_fonts"],
                "per_page_debiased": [round(v, 5) for v in info["per_page_debiased"]],
                "per_page_raw": [round(v, 5) for v in info["per_page_raw"]],
                "breaks_hash": info["breaks_hash"],
            }
        )
    return archive, best_by_face


def solve(pages, reports, preferred=(), *, ballot_cfg=None, budget=96):
    origin = pages[0].origin
    if any(p.origin != origin or p.family != pages[0].family for p in pages):
        raise ValueError("inconsistent book defaults")

    # Separate per-frame initial container padding mismatch from shared book measure width.
    all_biases = [v for p in pages for v in p.frame_width_bias.values()]
    if len(all_biases) >= 2:
        book_median_bias = median(all_biases)
        for p in pages:
            p.frame_width_offsets = {
                k: v - book_median_bias for k, v in p.frame_width_bias.items()
            }
    else:
        for p in pages:
            p.frame_width_offsets = {}

    evaluated = {}

    def evaluate(style):
        scores = [p.test_debiased(style) for p in pages]
        steps = [p.history[-1] for p in pages]
        admissible = None not in scores
        per_page_deb = [v.get("debiased_loss", v.get("loss", float("inf"))) for v in steps]
        per_page_raw = [v.get("loss", float("inf")) for v in steps]
        per_page_geom = [v.get("geometry_loss", v.get("loss", float("inf"))) for v in steps]
        breaks = [v.get("breaks", v.get("error")) for v in steps]
        if admissible:
            evaluated[style] = {
                "admissible": True,
                "debiased_sum": sum(per_page_deb),
                "geometry_sum": sum(per_page_geom),
                "raw_sum": sum(per_page_raw),
                "density_ratio": float(median([v.get("density_ratio", 1.0) for v in steps])),
                "edge_sim": float(median([v.get("edge_sim", 0.0) for v in steps])),
                "embedded_fonts": sorted({f for v in steps for f in v.get("fonts", [])}),
                "per_page_debiased": per_page_deb,
                "per_page_raw": per_page_raw,
                "breaks_hash": str(breaks),
            }
        return per_page_deb, breaks, admissible

    def propose_optics(style):
        obs = []
        for p in pages:
            obs.extend(p.optical_observations_for(style))
        if not obs:
            return
        yield from multi_frame_corrections(obs, style)

    # Combine autocorrelation pitch with justified-prose BlockOptics pitch when available.
    pitch_estimates = []
    justified_pitches = []
    for p in pages:
        if t := p.observation.pitch(origin.pitch * 1.5):
            pitch_estimates.append(t / 1.5)
        for k, blk in p.scan_optics.items():
            box_w = max(1.0, p.bounds[k][2] - p.bounds[k][0])
            if blk.justified_ratio >= 0.50 and blk.body_width >= 0.72 * box_w:
                justified_pitches.append(blk.pitch)
            pitch_estimates.append(blk.pitch)
    init_pitch = median(justified_pitches) if justified_pitches else (
        median(pitch_estimates) if pitch_estimates else None
    )

    # Evidence-backed families that must never be starved of Phase 1/2 optical & geometry sweeps.
    default_family = typst_family_name(pages[0].family)
    priority_fams = []
    for opt in preferred:
        if opt["family"] not in priority_fams:
            priority_fams.append(opt["family"])
    if default_family not in priority_fams:
        priority_fams.append(default_family)
    onnx_scripts = Counter(v["script_class"] for p in pages for v in p.votes)
    for script, count in onnx_scripts.most_common(2):
        if count >= 2 and (face := resolve(script, "regular")) and face[0] not in priority_fams:
            priority_fams.append(face[0])

    best, stats = search(
        origin,
        starts(pages, reports, preferred),
        evaluate,
        budget=budget,
        pitch=init_pitch,
        propose_optics=propose_optics,
        family_diverse=True,
        priority_families=tuple(priority_fams[:3]),
    )

    archive, best_by_face = _build_pareto_archive(pages, reports, evaluated, preferred)
    arbitration_result = None

    # A10.7 Visual Arbitration: select the BEST-OPTIMIZED weight per distinct competing family
    # (never pitting an unoptimized default weight against a fully swept family!), then run
    # order-reversed self-labeled high-res blind visual arbitration on actual optimized renders.
    if ballot_cfg is not None and len(archive) >= 2:
        top = archive[0]
        contenders = [top]
        seen_families = {top["family"]}
        margin = 0.08 * len(pages)
        # Collapse archive to the best-loss optimized representative of each competing family,
        # carrying family-level ballot_selected / ONNX agreement flags.
        ballot_families = {o["family"] for o in preferred}
        best_per_family = {}
        for row in archive:
            fam = row["family"]
            if fam in seen_families:
                continue
            prev = best_per_family.get(fam)
            if prev is None or row["debiased_loss"] < prev["debiased_loss"]:
                best_per_family[fam] = row
        ranked_families = sorted(
            best_per_family.values(),
            key=lambda row: (
                row["family"] not in ballot_families,
                -(row["onnx_script_agreement"] or 0.0),
                row["debiased_loss"],
            ),
        )
        for row in ranked_families:
            if len(contenders) >= 3:
                break
            within_margin = (
                row["debiased_loss"] <= top["debiased_loss"] + margin
                or row["geometry_loss"] <= top["geometry_loss"] + margin
            )
            if not within_margin:
                continue
            contenders.append(row)
            seen_families.add(row["family"])
        # If fewer than 3 contenders, add the strongest distinct-weight challenger of top family
        # when its optical density is closer to 1.0 or loss is tightly competitive.
        if len(contenders) < 3:
            for row in archive[1:]:
                if len(contenders) >= 3:
                    break
                if (
                    row["family"] == top["family"]
                    and row["weight"] != top["weight"]
                    and row["debiased_loss"] <= top["debiased_loss"] + 0.03 * len(pages)
                ):
                    contenders.append(row)

        if len(contenders) >= 2:
            from .ballot import arbitrate_candidates

            # Pick the page with the largest active scan optical coverage for high-res comparison.
            anchor_page = max(
                pages,
                key=lambda p: (
                    sum(b.total_bands for b in p.scan_optics.values()),
                    len(p.ids),
                ),
            )
            payload = []
            for item in contenders:
                key = (item["family"], item["weight"])
                s_obj = best_by_face[key]["style_obj"]
                pdf_bytes = anchor_page.probe_pdfs.get(s_obj)
                if pdf_bytes is not None:
                    payload.append(
                        {"style": s_obj, "pdf_bytes": pdf_bytes, "summary": item}
                    )
            if len(payload) >= 2:
                picked = arbitrate_candidates(
                    anchor_page, payload, ballot_cfg, anchor_page.d / "arbitration"
                )
                if picked is not None:
                    best = picked["style"]
                    arbitration_result = {
                        "anchor_sample": int(anchor_page.d.name),
                        "selected": picked["summary"],
                        "contenders": [c["summary"] for c in payload],
                    }

    stats["live_font_starts"] = list(preferred)
    stats["pareto_count"] = len(archive)
    stats["arbitration"] = arbitration_result
    for p in pages:
        write(p.d / "joint.json", stats)
        write(p.d / "pareto.json", archive)
        result = p.save(best, "H20")
        if result["true_collisions"] > p.start["true_collisions"]:
            raise ValueError("recompiled selection regressed collisions")
        verify_scope(p.base, p.d / "H20", p.rect[2:], p.active)


def run(root, faces, *, ballot_cfg=None, budget=96):
    groups = defaultdict(list)
    reports = {}
    failures = []
    for i, path in enumerate(read(root / "split.json")):
        d = root / str(i)
        try:
            reports[i] = read(faces / str(i) / "faces.json")
            page = JointPage(d)
            groups[Path(path).parent].append(page)
        except (ValueError, FileNotFoundError) as exc:
            write(d / "joint-failure.json", str(exc))
            failures.append(i)
    for pages in groups.values():
        try:
            preferred = []
            if ballot_cfg is not None:
                from .ballot import vote

                for page in pages:
                    pick = vote(page.d, reports[int(page.d.name)], set(page.ids), ballot_cfg)
                    if pick:
                        preferred.append(pick)
            solve(pages, reports, preferred, ballot_cfg=ballot_cfg, budget=budget)
        except (ValueError, typst.TypstError) as exc:
            for page in pages:
                write(page.d / "joint-failure.json", str(exc))
                failures.append(int(page.d.name))
        finally:
            for page in pages:
                write(page.d / "probe-log.json", page.history)
    if failures:
        raise SystemExit(f"Failed samples: {failures}")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
