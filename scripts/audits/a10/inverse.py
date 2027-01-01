"""Bounded experiments with a shared body style on a fixed semantic graph."""

import sys
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from io import BytesIO
from math import isfinite
from pathlib import Path

import cv2
import numpy as np
import pdfplumber
import pypdfium2 as pdfium
import typst

from bookrecon.bench.strict_eval import _count_char_overlap_collisions
from bookrecon.ir.region_graph import RegionGraph
from bookrecon.typst_engine.literals import encode_typst_string_literal as quote

from ..a92.render import norm
from ..a92.scan import read, write
from ..a93.render import compile_source, trial
from ..a93.report import inspect
from .type_evidence import resolve


@dataclass(frozen=True)
class Style:
    pt: float
    pitch: float
    tracking: float
    width: float = 0
    weight: int = 400
    family: str = ""
    indent: float = 2.0

    def __post_init__(self):
        if not all(
            type(v) in (int, float) and isfinite(v)
            for v in (self.pt, self.pitch, self.tracking, self.width, self.indent)
        ):
            raise ValueError("invalid numeric type parameters")
        if (
            not 0 <= self.indent <= 4
            or type(self.weight) is not int
            or not 1 <= self.weight <= 1000
            or not isinstance(self.family, str)
        ):
            raise ValueError("invalid type face")

    def wrap(self, base):
        font = f"font:{quote(self.family)}," if self.family else ""
        lead = self.pitch - self.pt
        if min(self.pt, lead) <= 0:
            raise ValueError("invalid type metrics")
        return (
            f"it => {{set text({font}size:{self.pt}pt,tracking:{self.tracking}pt,weight:{self.weight}); "
            f"set par(leading:{lead}pt,spacing:{lead}pt); let prior={base}; prior(it)}}"
        )


def slots(tree, rect, extras):
    """Only borrow from adjacent blank tracks. Keep parent and siblings fixed."""
    if isinstance(tree, str):
        if tree != "_":
            yield tree, rect
        return
    axis, weights, children = tree
    dim = int(axis == "y")
    total = sum(weights)
    if not dim:
        # C may express a physical grid with arbitrary proportional weights.
        units_per_pt = total / (rect[2] - rect[0])
        for i, name in enumerate(children):
            if not isinstance(name, str) or name not in extras:
                continue
            for j in [i - 1, i + 1]:
                if 0 <= j < len(children) and children[j] == "_":
                    limit = max(0, weights[j] - 0.001 * units_per_pt)
                    change = min(limit, extras[name] * units_per_pt / 2)
                    if weights[i] + change <= 0:
                        raise ValueError("edit would collapse a track")
                    weights[j] -= change
                    weights[i] += change
    pos = rect[dim]
    for child, w in zip(children, weights, strict=True):
        box = list(rect)
        box[dim] = pos
        pos += w / total * (rect[dim + 2] - rect[dim])
        box[dim + 2] = pos
        yield from slots(child, box, extras)


def evidence(rows, ids):
    # Sparse six-character windows share OCR evidence with the five-character audit.
    for i in ids:
        x, y, r, b, t, _ = rows[i - 1]
        s = norm(t)
        if len(s) >= 6:
            for j in range(0, len(s) - 5, 6):
                yield s[j : j + 6], 0, x + (r - x) * j / len(s), (y + b) / 2
            yield s[-6:], 5, r, (y + b) / 2


def deviation(chars, refs, em):
    pairs = [(letter, c) for c in chars for letter in norm(c["text"])]
    seq = "".join(a for a, _ in pairs)
    losses = []
    for text, index, x, y in refs:
        start = seq.find(text)
        if start < 0 or seq.find(text, start + 1) >= 0:
            losses.append(6.0)
            continue
        c = pairs[start + index][1]
        dx = c["x1" if index else "x0"] - x
        dy = (c["top"] + c["bottom"]) / 2 - y
        losses.append(float(np.log1p(np.hypot(dx, dy) / em)))
    return float(np.mean(losses)) if losses else None


def render(blob):
    with pdfium.PdfDocument(blob) as doc:
        if len(doc) != 1:
            raise ValueError("spill")
        return np.array(doc[0].render(scale=1.5).to_pil().convert("RGB"))


def protect(before, after, boxes):
    delta = np.any(before != after, axis=2)
    for x, y, r, b in boxes:
        delta[max(0, int(y * 1.5)) : int(b * 1.5) + 1, max(0, int(x * 1.5)) : int(r * 1.5) + 1] = (
            False
        )
    return int(delta.sum())


class Page:
    def __init__(self, d, first=None, parent=None):
        self.d = d
        choice = (
            parent
            or read(d / ("baseline.json" if (d / "baseline.json").exists() else "status.json"))[
                "selected"
            ]
        )
        if not choice or not choice.startswith("H") or not choice[1:].isdigit():
            raise ValueError("missing live decision")
        self.base = d / choice
        self.plan = read(self.base / "proposal.json")
        self.graph = RegionGraph.model_validate_json((self.base / "graph.json").read_text())
        data = read(d / "ocr.json")
        self.rect = [0, 0, *data["size"]]
        t = read(d / "theme.json")
        self.origin = Style(t["pt"], t["pitch"], t["tracking"])
        self.family = t["font"]
        self.active = {
            s.order[0]
            for s in self.graph.composition.streams
            if s.role == "body" and s.style in ("indented", "plain")
        }
        self.local = first is not None
        if self.local and any(
            s.order[0] == first and s.style in ("strong", "display")
            for s in self.graph.composition.streams
        ):
            self.origin = replace(self.origin, weight=700)
        self.fixed = {}
        if first is not None:
            if first not in {
                s.order[0]
                for s in self.graph.composition.streams
                if s.role in ("heading", "caption", "running", "aside") and s.style != "upright"
            }:
                raise ValueError("unavailable local target")
            if parent:
                self.fixed = dict.fromkeys(
                    self.active, Style(**read(self.base / "search.json")["selected"])
                )
            self.active = {first}
        self.frames = {}
        self.ids = []
        for s in self.plan["streams"]:
            key = int(s["frames"][0][1:])
            if key in self.active:
                self.frames.update(dict.fromkeys(s["frames"], key))
                self.ids.extend(i for p in s["paragraphs"] for i in p)
        self.refs = list(evidence(data["rows"], self.ids))
        if self.local and not self.refs:
            for i in self.ids:
                x, y, _r, b, t, _ = data["rows"][i - 1]
                if norm(t):
                    self.refs.append((norm(t), 0, x, (y + b) / 2))
        self.votes = [v for i, v in read(d / "type-evidence.json").items() if int(i) in self.ids]
        blob = (self.base / "trial.pdf").read_bytes()
        self.before = render(blob)
        self.scan = cv2.resize(
            cv2.imread(str(d / "scan.png"), 0),
            self.before.shape[1::-1],
            interpolation=cv2.INTER_AREA,
        )
        self.bounds = dict(slots(self.plan["tree"], self.rect, {}))
        self.history = []
        self.start = self.evaluate(blob, self.bounds)

    def program(self, style):
        plan = deepcopy(self.plan)
        boxes = dict(slots(plan["tree"], self.rect, dict.fromkeys(self.frames, style.width)))
        return plan, boxes, self.fixed | dict.fromkeys(self.active, style)

    def evaluate(self, blob, boxes):
        image = render(blob)
        area = [self.bounds[k] for k in self.frames]
        if protect(self.before, image, area + [boxes[k] for k in self.frames]):
            raise ValueError("nonlocal change")
        with pdfplumber.open(BytesIO(blob)) as doc:
            chars = doc.pages[0].chars
            text = Counter(norm("".join(c["text"] for c in chars)))
            if hasattr(self, "text") and text != self.text:
                raise ValueError("content changed")
            self.text = text
            if any(
                c["x0"] < -0.1
                or c["top"] < -0.1
                or c["x1"] > self.rect[2] + 0.1
                or c["bottom"] > self.rect[3] + 0.1
                for c in chars
            ):
                raise ValueError("outside")
            collisions = _count_char_overlap_collisions(chars)
            return self.score(image, chars, area) | {"collisions": collisions}

    def score(self, image, chars, area):
        loss = deviation(chars, self.refs, self.origin.pt)
        if loss is None:
            raise ValueError("no body evidence")
        mask = np.zeros(self.scan.shape, bool)
        for x, y, r, b in area:
            mask[int(1.5 * y) : int(1.5 * b), int(1.5 * x) : int(1.5 * r)] = True

        def density(gray):
            return np.maximum(0, 225.0 - gray) * mask

        a = density(self.scan)
        b = density(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
        profile = float(np.abs(a.sum(1) - b.sum(1)).sum() / max(1, a.sum()))
        return {
            "loss": loss + 0.4 * profile,
            "ends": loss,
            "profile": profile,
        }

    def compile_probe(self, code, event):
        return typst.compile_with_warnings(
            code.encode(), root=str(self.d.resolve()), font_paths=["fonts"]
        )

    def test(self, style):
        event = {"parameters": asdict(style)}
        self.history.append(event)
        try:
            plan, boxes, styles = self.program(style)
            code = compile_source(self.d, plan, True, graph=self.graph, typography=styles)
            blob, warnings = self.compile_probe(code, event)
            if any("unknown font" in str(w) for w in warnings):
                raise ValueError("missing font")
            result = self.evaluate(blob, boxes)
            event.update(result)
            if (
                result["collisions"] > self.start["collisions"]
                or result["loss"] > self.start["loss"] + 1e-6
            ):
                raise ValueError("regression")
            return result["loss"]
        except (ValueError, typst.TypstError) as e:
            event["error"] = str(e)[:180]
            return None

    def save(self, style, tag):
        dest = self.d / tag
        dest.mkdir()
        write(
            dest / "search.json",
            {
                "baseline": self.start,
                "selected": asdict(style),
                "steps": self.history,
                "scope": sorted(self.active),
                "inherited": {str(k): asdict(v) for k, v in self.fixed.items()},
            },
        )
        plan, boxes, styles = self.program(style)
        write(dest / "graph.json", self.graph.model_dump())
        write(dest / "proposal.json", plan)
        write(dest / "report.json", trial(dest, graph=self.graph, typography=styles))
        write(dest / "checks.json", inspect(dest))
        return self.evaluate((dest / "trial.pdf").read_bytes(), boxes)


def optimize(pages):
    origin = pages[0].origin
    if any(p.origin != origin or p.family != pages[0].family for p in pages):
        raise ValueError("incompatible shared style")
    best = origin
    minimum = sum(p.start["loss"] for p in pages)
    seen = set()

    def probe(s):
        nonlocal minimum, best
        if s in seen:
            return
        seen.add(s)
        scores = [p.test(s) for p in pages]
        if None not in scores and sum(scores) < minimum - 1e-6:
            minimum = sum(scores)
            best = s

    probe(origin)
    votes = Counter(v["script_class"] for p in pages for v in p.votes)

    for script, n in votes.most_common(2):
        face = resolve(script, "regular")
        if n >= 2 and face:
            probe(replace(origin, family=face[0], weight=face[1]))
    if len(pages) == 1 and pages[0].local and votes:
        script = votes.most_common(1)[0][0]
        weight = Counter(v["weight_class"] for v in pages[0].votes).most_common(1)[0][0]
        face = resolve(script, weight)
        if face:
            probe(replace(origin, family=face[0], weight=face[1]))
    for step in (1, 0.5):
        for field, delta in [
            ("tracking", 0.025 * origin.pt),
            ("width", 0.55 * origin.pt),
            ("pitch", 0.03 * origin.pitch),
        ]:
            base = best
            for sign in (-1, 1):
                probe(replace(base, **{field: getattr(base, field) + delta * sign * step}))
        base = best
        for sign in (-1, 1):
            change = origin.pt * 0.02 * step * sign
            for factor in (0, 1):
                probe(replace(base, pt=base.pt + change, tracking=base.tracking - factor * change))
    if votes:
        base = best
        for weight in (300, 500, 700):
            probe(replace(base, weight=weight))
    return best


def run(root, tag):
    if not tag.startswith("H") or not tag[1:].isdigit():
        raise ValueError("invalid candidate label")
    failures = []
    groups = {}
    for i, path in enumerate(read(root / "split.json")):
        groups.setdefault(Path(path).parent, []).append(root / str(i))
    for dirs in groups.values():
        try:
            pages = [Page(d) for d in dirs]
            best = optimize(pages)
            for p in pages:
                print(p.d, best, p.save(best, tag), flush=True)
        except (ValueError, TypeError) as e:
            failures.extend(dirs)
            print(dirs, str(e), flush=True)
            for d in dirs:
                write(d / (tag + "-failure.json"), str(e))
    if failures:
        raise SystemExit(f"Unresolved parameter search for {failures}")


def verify_scope(before, after, size, first_ids):
    """An edit owns the full flow chain, never its unrelated neighbors."""
    allowed = []
    images = []
    protected = []
    original = read(before / "graph.json")["composition"]["streams"]
    owned = {i for s in original if s["order"][0] in first_ids for i in s["order"]}
    if not first_ids or not first_ids.issubset({s["order"][0] for s in original}):
        raise ValueError("unknown local target")
    for folder in (before, after):
        if read(folder / "report.json")["pages"] != 1:
            raise ValueError("resolve spill before local edits")
        plan = read(folder / "proposal.json")
        frames = dict(slots(plan["tree"], [0, 0, *size], {}))
        other = {}
        for key, box in frames.items():
            if key.startswith("R") and int(key[1:]) in owned:
                allowed.append(box)
            else:
                other[key] = box
        protected.append(other)
        images.append(render((folder / "trial.pdf").read_bytes()))
    delta = protect(*images, allowed)
    changed = protected[0] != protected[1]
    write(
        after / "scope.json",
        {"owned": sorted(owned), "outside_changed_pixels": delta, "other_frames_changed": changed},
    )
    if changed or delta:
        raise ValueError("local change affected a protected region")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
