"""Generate shared parameter proposals from aggregate scan/render differences."""

from dataclasses import replace
from statistics import median


def corrections(target, current, s, tail_symbols):
    if not target or not current:
        return
    width = s.width + target.body_width - current.body_width
    pitch = s.pitch + target.pitch - current.pitch
    indent_pt = s.indent * s.pt + target.first_indent - current.first_indent
    if abs(width - s.width) > 2.0 * s.pt or not s.pt * 0.85 < pitch < 2.6 * s.pt:
        return
    advance = target.advance_delta(current, tail_symbols, s.pt)
    scales = [1.0]
    if current.ink_height > 0 and target.ink_height > 0:
        scales.append(target.ink_height / current.ink_height)
    if current.ink_area > 0 and target.ink_area > 0:
        scales.append((target.ink_area / current.ink_area) ** 0.5)
    seen_scales = []
    for scale in scales:
        if not 0.80 <= scale <= 1.25:
            continue
        if any(abs(scale - prev) < 0.004 for prev in seen_scales):
            continue
        seen_scales.append(scale)
        size = s.pt * scale
        if size >= pitch * 0.99:
            continue
        indent = min(4.0, max(0.0, indent_pt / size))
        candidate = replace(s, width=width, pitch=pitch, indent=indent, pt=size)
        yield candidate
        if advance is not None:
            # Approximate natural width by the actual ink span in the rendered tail.
            natural = current.terminal_width / (tail_symbols - 1) - s.tracking
            tracking = s.tracking + advance - natural * (scale - 1)
            if abs(tracking) < 0.16 * size:
                yield replace(candidate, tracking=tracking)
                if scale == 1.0:
                    yield replace(s, tracking=s.tracking + advance)
        elif scale != 1.0 and current.body_width > 0:
            # Keep total line advance approximately stationary when jumping font size.
            compensated = s.tracking - (size - s.pt)
            if abs(compensated) < 0.16 * size:
                yield replace(candidate, tracking=compensated)


def face_starts(metrics, length):
    """Give each physical face a chance at comparable ink area and text extent."""
    if length < 2:
        return
    groups = {}
    for style, (loss, target, current, _) in metrics.items():
        if target and current and current.ink_area > 0:
            groups.setdefault((style.family, style.weight), []).append(
                (loss, style, target, current)
            )
    for group in groups.values():
        _, s, target, current = min(group, key=lambda row: row[0])
        size = median(v.pt * (a.ink_area / b.ink_area) ** 0.5 for _, v, a, b in group)
        if not 0.80 * s.pt < size < min(s.pitch * 0.99, 1.25 * s.pt):
            continue
        # Justified interiors distort this estimate. Use it only as a starting point.
        advance = (current.span() / length - s.tracking) * size / s.pt
        tracking = target.span() / length - advance
        if abs(tracking) > size * 0.18:
            continue
        emitted = False
        for item in corrections(target, current, s, 0):
            emitted = True
            for t in (tracking, s.tracking, (tracking + s.tracking) / 2):
                yield replace(
                    item, pt=size, indent=min(4.0, item.indent * item.pt / size), tracking=t
                )
            break
        if not emitted:
            for t in (tracking, s.tracking, (tracking + s.tracking) / 2):
                yield replace(
                    s,
                    pt=size,
                    indent=min(4.0, s.indent * s.pt / size),
                    tracking=t,
                )


def multi_frame_corrections(observations, s):
    """Generate book-shared parameter proposals from multi-paragraph, multi-frame observations.

    observations is a sequence of dicts with keys:
      scan: BlockOptics
      trial: BlockOptics
      responds_to_width: bool (whether the frame has adjacent blank tracks)
      indented_style: bool (whether the stream applies paragraph indentation)
      tail_symbols: list[int] (optional per-paragraph last-line char counts)
      allow_area_scale: bool (False on noisy real scans with unknown face/dot-gain)
    """
    valid = [o for o in observations if o.get("scan") is not None and o.get("trial") is not None]
    if not valid:
        return

    justified_valid = [
        o
        for o in valid
        if o["scan"].justified_ratio >= 0.50 and o.get("width_fill_ratio", 1.0) >= 0.72
    ]
    pitch_pool = justified_valid or valid
    pitch_deltas = [o["scan"].pitch - o["trial"].pitch for o in pitch_pool]
    pitch = s.pitch + median(pitch_deltas)
    if not s.pt * 0.85 < pitch < 2.6 * s.pt:
        pitch = s.pitch

    width_deltas = [
        o["scan"].body_width - o["trial"].body_width
        for o in justified_valid
        if o.get("responds_to_width") and not o["scan"].wrap_shifted
    ]
    width_ratios = [
        o["scan"].body_width / o["trial"].body_width
        for o in justified_valid
        if o.get("responds_to_width")
        and not o["scan"].wrap_shifted
        and o["trial"].body_width > 0
        and o["scan"].body_width > 0
    ]
    width = s.width + median(width_deltas) if width_deltas else s.width
    if abs(width - s.width) > 2.5 * s.pt:
        width = s.width + max(-2.5 * s.pt, min(2.5 * s.pt, width - s.width))
    iso_width_ratio = median(width_ratios) if width_ratios else None

    indent_deltas = []
    for o in valid:
        if not o.get("indented_style") or o["scan"].wrap_shifted:
            continue
        s_ind = o["scan"].indented_offsets
        t_ind = o["trial"].indented_offsets
        if s_ind and t_ind:
            indent_deltas.append(median(s_ind) - median(t_ind))
    indent_pt = s.indent * s.pt + (median(indent_deltas) if indent_deltas else 0.0)

    # Collect natural tail advance deltas across matched paragraphs of equal band count.
    advance_deltas = []
    natural_advances = []
    for o in valid:
        s_pars = o["scan"].paragraphs
        t_pars = o["trial"].paragraphs
        tails = o.get("tail_symbols") or []
        if len(s_pars) != len(t_pars) or not s_pars:
            continue
        for idx, (sp, tp) in enumerate(zip(s_pars, t_pars, strict=True)):
            sym = tails[idx] if idx < len(tails) else 0
            adv = sp.advance_delta(tp, sym, s.pt)
            if adv is not None and sym >= 5:
                advance_deltas.append(adv)
                natural_advances.append(tp.terminal_width / (sym - 1) - s.tracking)

    adv_delta = median(advance_deltas) if advance_deltas else None
    nat_adv = median(natural_advances) if natural_advances else None

    # Estimate size scale primarily from vertical ink height (more robust to scanner dot gain);
    # include sqrt(ink_area) only as a bounded secondary hypothesis.
    height_ratios = [
        o["scan"].ink_height / o["trial"].ink_height
        for o in valid
        if o["trial"].ink_height > 0 and o["scan"].ink_height > 0
    ]
    area_ratios = [
        (o["scan"].ink_area / o["trial"].ink_area) ** 0.5
        for o in valid
        if o["trial"].ink_area > 0 and o["scan"].ink_area > 0
    ]
    scales = [1.0]
    if height_ratios:
        scales.append(median(height_ratios))
    if (
        iso_width_ratio is not None
        and 0.80 <= iso_width_ratio <= 1.20
        and abs(iso_width_ratio - 1.0) >= 0.025
    ):
        # Iso-capacity coupled (width, pt) scale: preserves chars/line when narrowing or
        # widening a tight fixed-height column so width changes do not trigger instant spill.
        scales.append(iso_width_ratio)
    if area_ratios and any(o.get("allow_area_scale", True) for o in valid):
        scales.append(median(area_ratios))

    # Line-count conservation advance estimate on justified multi-line blocks:
    # when scan and trial have matched measure width, a persistent difference in total
    # line count directly indicates mean character advance (pt + tracking) error.
    line_ratio_samples = [
        o["scan"].total_bands / o["trial"].total_bands
        for o in justified_valid
        if not o["scan"].wrap_shifted
        and o["scan"].total_bands >= 6
        and o["trial"].total_bands >= 6
        and o["scan"].total_bands != o["trial"].total_bands
    ]
    line_adv_delta = None
    if line_ratio_samples:
        line_ratio = median(line_ratio_samples)
        if 0.86 <= line_ratio <= 1.16:
            eff_adv = max(4.0, s.pt + s.tracking)
            line_adv_delta = 0.75 * (line_ratio - 1.0) * eff_adv

    seen = set()
    emitted = []
    for scale in scales:
        if not 0.82 <= scale <= 1.22:
            continue
        size = s.pt * scale
        if size >= pitch * 0.99 or size <= 4.0:
            continue
        indent = min(4.0, max(0.0, indent_pt / size))
        base = replace(s, width=width, pitch=pitch, indent=indent, pt=size)
        for cand in _tracking_variants(base, s, scale, adv_delta, nat_adv):
            if cand not in seen and cand != s:
                seen.add(cand)
                emitted.append(cand)
        if line_adv_delta is not None and scale == 1.0:
            t_line = s.tracking + line_adv_delta
            if abs(t_line) < 0.16 * size:
                cand_line = replace(base, tracking=t_line)
                if cand_line not in seen and cand_line != s:
                    seen.add(cand_line)
                    emitted.append(cand_line)
            pt_line = s.pt + line_adv_delta
            if 4.0 < pt_line < pitch * 0.99 and 0.85 <= pt_line / s.pt <= 1.15:
                cand_pt = replace(
                    base, pt=pt_line, indent=min(4.0, max(0.0, indent_pt / pt_line))
                )
                if cand_pt not in seen and cand_pt != s:
                    seen.add(cand_pt)
                    emitted.append(cand_pt)
    # Also emit pure geometry-only adjustments (pitch/width/indent individually) so a noisy
    # combined jump cannot hide a clean single-axis win.
    for cand in (
        replace(s, pitch=pitch),
        replace(s, width=width),
        replace(s, width=width, pitch=pitch),
        replace(s, indent=min(4.0, max(0.0, indent_pt / s.pt))),
    ):
        if cand not in seen and cand != s and cand.pt < cand.pitch:
            seen.add(cand)
            emitted.append(cand)
    yield from emitted


def _tracking_variants(candidate, base_style, scale, adv_delta, nat_adv):
    yield candidate
    size = candidate.pt
    if adv_delta is not None and nat_adv is not None:
        tracking = base_style.tracking + adv_delta - nat_adv * (scale - 1.0)
        if abs(tracking) < 0.16 * size:
            yield replace(candidate, tracking=tracking)
            if scale == 1.0:
                yield replace(base_style, tracking=base_style.tracking + adv_delta)
    elif scale != 1.0:
        compensated = base_style.tracking - (size - base_style.pt)
        if abs(compensated) < 0.16 * size:
            yield replace(candidate, tracking=compensated)


def refine(seed, metrics, evaluate, budget, length):
    """Iterate the measurements only against the original raster; no test edits here."""

    def best():
        return min(metrics, key=lambda s: metrics[s][0])

    def probe(trial):
        if trial not in metrics and len(metrics) < budget:
            evaluate(trial)

    start = best()
    for trial in face_starts(metrics, length):
        probe(trial)
    for _ in range(3):
        chosen = best()
        _, target, current, symbols = metrics[chosen]
        for proposal in corrections(target, current, chosen, symbols):
            probe(proposal)
        if chosen == best():
            break
    for step in (1, 0.5, 0.25, 0.125, 0.0625):
        if len(metrics) >= budget:
            break
        for attr, amount in (
            ("indent", 0.5),
            ("width", seed.pt * 0.09),
            ("pitch", seed.pitch * 0.008),
            ("pt", seed.pt * 0.018),
            ("tracking", seed.pt * 0.012),
        ):
            base = best()
            for sign in (-1, 1):
                delta = sign * amount * step
                value = getattr(base, attr) + delta
                if attr == "indent" and not 0 <= value <= 4:
                    continue
                if (attr == "pitch" and value <= base.pt) or (attr == "pt" and value >= base.pitch):
                    continue
                trial = replace(base, **{attr: value})
                probe(trial)
                if attr == "pt":
                    probe(replace(trial, tracking=base.tracking - delta))
        chosen = best()
        _, target, current, symbols = metrics[chosen]
        for proposal in corrections(target, current, chosen, symbols):
            probe(proposal)
    return best(), {
        "before": metrics[start][0],
        "after": metrics[best()][0],
        "probes": len(metrics),
    }
