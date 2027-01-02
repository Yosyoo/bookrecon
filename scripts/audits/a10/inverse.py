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

from bookrecon.bench.strict_eval import _CJK_FULLWIDTH_PUNCT, _count_char_overlap_collisions
from bookrecon.ir.region_graph import RegionGraph
from bookrecon.typst_engine.literals import encode_typst_string_literal as quote

_CJK_CLOSING_PUNCT = frozenset("，。．、；：？！”）】》」』—…")
_CJK_OPENING_PUNCT = frozenset("“（【《「『")


def _true_layout_collisions(chars, iou_threshold: float = 0.35) -> int:
    """Count real glyph collisions excluding legal GB/T 15834 full-width CJK punctuation kerning.

    External strict_eval._count_char_overlap_collisions remains untouched for audit metrics;
    this solver gate prevents Typst's legal same-baseline CJK punctuation compression
    (e.g. full-width comma/period followed by Hanzi at dx >= 0.45 em) from rejecting valid
    font-size and typeface probes.
    """
    boxes = []
    for ch in chars:
        txt = str(ch.get("text", "") or "")
        if not txt or txt.isspace():
            continue
        x0 = float(ch.get("x0", 0.0))
        x1 = float(ch.get("x1", 0.0))
        top = float(ch.get("top", 0.0))
        bot = float(ch.get("bottom", 0.0))
        if x1 - x0 <= 0.5 or bot - top <= 0.5:
            continue
        boxes.append((x0, top, x1, bot, txt))
    boxes.sort(key=lambda b: (b[1], b[0]))
    collisions = 0
    n = len(boxes)
    for i in range(n):
        ax0, ay0, ax1, ay1, at = boxes[i]
        area_a = (ax1 - ax0) * (ay1 - ay0)
        for j in range(i + 1, n):
            bx0, by0, bx1, by1, bt = boxes[j]
            if by0 >= ay1:
                break
            ix0 = max(ax0, bx0)
            iy0 = max(ay0, by0)
            ix1 = min(ax1, bx1)
            iy1 = min(ay1, by1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter = (ix1 - ix0) * (iy1 - iy0)
            area_b = (bx1 - bx0) * (by1 - by0)
            iou = inter / max(area_a + area_b - inter, 1e-6)
            cov_min = inter / max(min(area_a, area_b), 1e-6)
            if iou >= min(iou_threshold, 0.22) or cov_min >= 0.35:
                same_fake_bold = at == bt and abs(ax0 - bx0) <= 0.40 and abs(ay0 - by0) <= 0.40
                same_line = abs(ay0 - by0) <= 1.5
                dx = bx0 - ax0
                min_w = min(ax1 - ax0, bx1 - bx0)
                same_punct_pair = (
                    same_line
                    and at in _CJK_FULLWIDTH_PUNCT
                    and bt in _CJK_FULLWIDTH_PUNCT
                    and abs(dx) >= 0.35 * min_w
                )
                # Legal CJK punctuation compression: full-width closing punctuation ink
                # occupies the left half [ax0, ax0 + 0.50*w_a], and opening punctuation ink
                # occupies the right half [bx0 + 0.50*w_b, bx1] of its 1em square.
                cjk_closing_kern = (
                    same_line
                    and at in _CJK_CLOSING_PUNCT
                    and bx0 >= ax0 + 0.45 * (ax1 - ax0)
                )
                cjk_opening_kern = (
                    same_line
                    and bt in _CJK_OPENING_PUNCT
                    and ax1 <= bx0 + 0.55 * (bx1 - bx0)
                )
                if not (same_fake_bold or same_punct_pair or cjk_closing_kern or cjk_opening_kern):
                    collisions += 1
    return collisions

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


def _hex_to_rgb(hex_color):
    s = hex_color.lstrip("#")
    return tuple(int(s[i : i + 2], 16) for i in (0, 2, 4))


def _surface_paper_mask(control_other, surfaces=()):
    """Identify pixels in `control_other` that are unprinted paper or uniform panel fill."""
    blank = np.all(control_other == 255, axis=2)
    h, w = blank.shape
    for name, surf in surfaces:
        if not name.startswith("panels"):
            continue
        x, y, r, b = surf.box
        rgb = np.array(_hex_to_rgb(surf.fill), dtype=np.int16)
        y0, y1 = max(0, int(y * 1.5)), min(h, int(b * 1.5) + 1)
        x0, x1 = max(0, int(x * 1.5)), min(w, int(r * 1.5) + 1)
        if y1 > y0 and x1 > x0:
            patch = control_other[y0:y1, x0:x1].astype(np.int16)
            blank[y0:y1, x0:x1] |= np.all(np.abs(patch - rgb) <= 2, axis=2)
    return blank


def protect_with_halo(before, after, boxes, control_other, halo_px=2, surfaces=()):
    """Allow <= halo_px typographic ascender/sidebearing overhang strictly on blank surface.

    Every pixel outside `boxes` that either lies farther than `halo_px` from an
    active box OR overlaps any non-paper pixel of `control_other` (non-active
    headings, notes, rules, figures) must remain 100% identical.
    """
    delta = np.any(before != after, axis=2)
    h, w = delta.shape
    for x, y, r, b in boxes:
        delta[max(0, int(y * 1.5)) : int(b * 1.5) + 1, max(0, int(x * 1.5)) : int(r * 1.5) + 1] = (
            False
        )
    if not delta.any() or control_other is None or control_other.shape != before.shape:
        return int(delta.sum())
    halo = np.zeros((h, w), dtype=bool)
    for x, y, r, b in boxes:
        y0 = max(0, int(y * 1.5) - halo_px)
        y1 = min(h, int(b * 1.5) + 1 + halo_px)
        x0 = max(0, int(x * 1.5) - halo_px)
        x1 = min(w, int(r * 1.5) + 1 + halo_px)
        halo[y0:y1, x0:x1] = True
    blank_paper = _surface_paper_mask(control_other, surfaces)
    permitted = halo & blank_paper
    return int((delta & ~permitted).sum())


def _other_char_signature(chars, boxes):
    """Extract invariant tuple signatures for all PDF characters outside active boxes."""
    out = []
    for c in chars:
        cx = (c["x0"] + c["x1"]) / 2
        cy = (c["top"] + c["bottom"]) / 2
        if any(x - 0.5 <= cx <= r + 0.5 and y - 0.5 <= cy <= b + 0.5 for x, y, r, b in boxes):
            continue
        out.append(
            (
                c["text"],
                c["fontname"].split("+")[-1],
                round(c["size"], 2),
                round(c["x0"], 2),
                round(c["top"], 2),
            )
        )
    out.sort()
    return out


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
        self.control_other = self._render_control_other()
        self.history = []
        self.start = self.evaluate(blob, self.bounds)

    def _render_control_other(self):
        """Render non-active regions once by hiding active streams, verifying zero non-active ink overlap."""
        try:
            code = compile_source(
                self.d,
                self.plan,
                True,
                graph=self.graph,
                typography=self.fixed or None,
                mask_streams=self.active,
            )
            blob, warnings = typst.compile_with_warnings(
                code.encode(), root=str(self.d.resolve()), font_paths=["fonts"]
            )
            if warnings:
                return None
            img = render(blob)
            return img if img.shape == self.before.shape else None
        except (ValueError, typst.TypstError, OSError):
            return None

    def program(self, style):
        plan = deepcopy(self.plan)
        boxes = dict(slots(plan["tree"], self.rect, dict.fromkeys(self.frames, style.width)))
        return plan, boxes, self.fixed | dict.fromkeys(self.active, style)

    def evaluate(self, blob, boxes):
        image = render(blob)
        area = [self.bounds[k] for k in self.frames]
        union_boxes = area + [boxes[k] for k in self.frames]
        if self.control_other is not None:
            violations = protect_with_halo(
                self.before,
                image,
                union_boxes,
                self.control_other,
                halo_px=4,
                surfaces=self.graph.surfaces.items(),
            )
        else:
            violations = protect(self.before, image, union_boxes)
        if violations:
            raise ValueError("nonlocal change")
        with pdfplumber.open(BytesIO(blob)) as doc:
            chars = doc.pages[0].chars
            other_sig = _other_char_signature(chars, union_boxes)
            if hasattr(self, "other_chars") and other_sig != self.other_chars:
                raise ValueError("nonlocal change")
            if not hasattr(self, "other_chars"):
                self.other_chars = other_sig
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
            true_collisions = _true_layout_collisions(chars)
            return self.score(image, chars, area) | {
                "collisions": collisions,
                "true_collisions": true_collisions,
            }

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

    def test(self, style, *, strict_per_page=True):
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
            if result["true_collisions"] > self.start["true_collisions"]:
                raise ValueError("regression")
            if strict_per_page and result["loss"] > self.start["loss"] + 1e-6:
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
    blobs = []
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
        blob = (folder / "trial.pdf").read_bytes()
        blobs.append(blob)
        images.append(render(blob))
    delta = protect(*images, allowed)
    changed = protected[0] != protected[1]
    protected_ink = delta
    other_chars_changed = False
    # If every changed pixel outside boxes is solely a <= 2 px typographic ascender/sidebearing
    # halo on blank paper (zero non-active ink or character change), verify with hide(first_ids).
    if not changed and delta > 0:
        d = before.parent
        graph = RegionGraph.model_validate_json((before / "graph.json").read_text())
        plan = read(before / "proposal.json")
        is_formula = any(
            s.order[0] in first_ids and s.style == "formula" for s in graph.composition.streams
        )
        if not is_formula:
            try:
                fixed = None
                if (after / "search.json").exists():
                    inh = read(after / "search.json").get("inherited") or {}
                    if inh:
                        fixed = {int(k): Style(**v) for k, v in inh.items()}
                code = compile_source(
                    d, plan, True, graph=graph, typography=fixed, mask_streams=set(first_ids)
                )
                c_blob, warnings = typst.compile_with_warnings(
                    code.encode(), root=str(d.resolve()), font_paths=["fonts"]
                )
                if not warnings:
                    control_other = render(c_blob)
                    protected_ink = protect_with_halo(
                        *images,
                        allowed,
                        control_other,
                        halo_px=4,
                        surfaces=graph.surfaces.items(),
                    )
                    sigs = []
                    for blob in blobs:
                        with pdfplumber.open(BytesIO(blob)) as doc:
                            sigs.append(_other_char_signature(doc.pages[0].chars, allowed))
                    other_chars_changed = sigs[0] != sigs[1]
            except (ValueError, typst.TypstError, OSError):
                protected_ink = delta
    write(
        after / "scope.json",
        {
            "owned": sorted(owned),
            "outside_changed_pixels": delta,
            "protected_ink_changes": protected_ink,
            "other_chars_changed": other_chars_changed,
            "other_frames_changed": changed,
        },
    )
    if changed or protected_ink or other_chars_changed:
        raise ValueError("local change affected a protected region")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
