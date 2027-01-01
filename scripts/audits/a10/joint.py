"""A10.4. Shared multi-start search across Typst line-break discontinuities."""

import sys
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import cv2
import typst

from bookrecon.solver.imprint import Impression

from ..a92.render import norm
from ..a92.scan import read, write
from .faces import candidates
from .inverse import Page, verify_scope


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


class JointPage(Page):
    def __init__(self, d):
        super().__init__(d)
        self.compiler = typst.Compiler(root=str(d.resolve()), font_paths=["fonts"])
        self.folder = d / "probes"
        self.folder.mkdir()

    def compile_probe(self, code, event):
        stem = self.folder / str(len(self.history))
        stem.with_suffix(".typ").write_text(code, encoding="utf-8")
        blob, warnings = self.compiler.compile_with_warnings(code.encode())
        stem.with_suffix(".pdf").write_bytes(blob)
        event["warnings"] = list(map(str, warnings))
        return blob, warnings

    def score(self, image, chars, area):
        sequence = norm("".join(c["text"] for c in chars))
        if not hasattr(self, "observation"):
            self.sequence = sequence
            self.observation = Impression.observe(
                self.scan, [[v * 1.5 for v in box] for box in area], self.origin.pt * 1.5
            )
        if self.sequence != sequence:
            raise ValueError("execution order or content changed")
        return self.observation.compare(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)) | {
            "breaks": topology(chars),
            "fonts": sorted({c["fontname"].split("+")[-1] for c in chars}),
        }


def starts(pages, reports, preferred=()):
    base = pages[0].origin
    observations = defaultdict(list)
    for p in pages:
        for option in candidates(reports[int(p.d.name)], set(p.ids)):
            observations[option["family"], option["weight"]].append(option)
    yield base

    for opt in preferred:
        key = opt["family"], opt["weight"]
        if key in observations:
            yield replace(base, family=key[0], weight=key[1])

    def rank(key):
        votes = observations[key]
        return -len(votes), median(v["shape"] for v in votes), key

    for family, weight in sorted(observations, key=rank)[:3]:
        votes = observations[family, weight]
        face = replace(base, family=family, weight=weight)
        yield face
        size = median(v["pt_from_ink"] for v in votes)
        tracking = median(v["tracking_estimate"] for v in votes)
        if (
            abs(size - base.pt) < 0.12 * base.pt
            and abs(tracking) < 0.12 * base.pt
            and size < base.pitch
        ):
            yield replace(face, pt=size, tracking=tracking)


def search(origin, seeds, evaluate, budget=96, pitch=None):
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

    # Give the best distinct faces their own initial geometry sweeps.
    def diverse():
        options = {}
        for s in sorted(seen, key=loss):
            if seen[s][0] and all(x < float("inf") for x in seen[s][0]):
                options.setdefault((s.family, s.weight), s)
        return list(options.values())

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
                trial = replace(base, **{attr: value})
                result = probe(trial)
                if result and attr in ("width", "tracking") and result[1] != seen[base][1]:
                    probe(replace(base, **{attr: (value + getattr(base, attr)) / 2}))
        for sign in (-1, 1):
            change = sign * 0.035 * origin.pt * step
            for compensation in (0, 1):
                probe(
                    replace(
                        base, pt=base.pt + change, tracking=base.tracking - compensation * change
                    )
                )

    for step in (1, 0.5):
        for s in diverse()[:2]:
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
            {"style": asdict(s), "loss": loss(s), "admissible": seen[s][2]} for s in diverse()
        ],
    }


def solve(pages, reports, preferred=()):
    origin = pages[0].origin
    if any(p.origin != origin or p.family != pages[0].family for p in pages):
        raise ValueError("inconsistent book defaults")

    def evaluate(style):
        scores = [p.test(style) for p in pages]
        steps = [p.history[-1] for p in pages]
        return (
            [v.get("loss", float("inf")) for v in steps],
            [v.get("breaks", v.get("error")) for v in steps],
            None not in scores,
        )

    estimates = [t / 1.5 for p in pages if (t := p.observation.pitch(origin.pitch * 1.5))]
    best, stats = search(
        origin,
        starts(pages, reports, preferred),
        evaluate,
        pitch=median(estimates) if estimates else None,
    )
    stats["live_font_starts"] = list(preferred)
    for p in pages:
        write(p.d / "joint.json", stats)
        result = p.save(best, "H20")
        if result["loss"] > p.start["loss"] + 1e-6 or result["collisions"] > p.start["collisions"]:
            raise ValueError("recompiled selection regressed")
        verify_scope(p.base, p.d / "H20", p.rect[2:], p.active)


def run(root, faces, *, ballot_cfg=None):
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
            solve(pages, reports, preferred)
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
