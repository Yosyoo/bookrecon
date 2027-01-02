"""Generate shared parameter proposals from aggregate scan/render differences."""

from dataclasses import replace
from statistics import median


def corrections(target, current, s, tail_symbols):
    if not target or not current:
        return
    width = s.width + target.body_width - current.body_width
    pitch = s.pitch + target.pitch - current.pitch
    indent_pt = s.indent * s.pt + target.first_indent - current.first_indent
    if abs(width - s.width) > 1.5 * s.pt or not s.pt < pitch < 2.5 * s.pt:
        return
    advance = target.advance_delta(current, tail_symbols, s.pt)
    ratio = target.ink_height / current.ink_height
    for scale in (1, ratio):
        if not 0.90 <= scale <= 1.1:
            continue
        size = s.pt * scale
        if size >= pitch:
            continue
        indent = min(4, max(0, indent_pt / size))
        candidate = replace(s, width=width, pitch=pitch, indent=indent, pt=size)
        yield candidate
        if advance is not None:
            # Approximate natural width by the actual ink span in the rendered tail.
            natural = current.terminal_width / (tail_symbols - 1) - s.tracking
            tracking = s.tracking + advance - natural * (scale - 1)
            if abs(tracking) < 0.12 * size:
                yield replace(candidate, tracking=tracking)
                yield replace(s, tracking=s.tracking + advance)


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
        if not 0.90 * s.pt < size < min(s.pitch, 1.1 * s.pt):
            continue
        # Justified interiors distort this estimate. Use it only as a starting point.
        advance = (current.span() / length - s.tracking) * size / s.pt
        tracking = target.span() / length - advance
        if abs(tracking) > size * 0.12:
            continue
        for item in corrections(target, current, s, 0):
            for t in (tracking, s.tracking, (tracking + s.tracking) / 2):
                yield replace(
                    item, pt=size, indent=min(4, item.indent * item.pt / size), tracking=t
                )
            break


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
