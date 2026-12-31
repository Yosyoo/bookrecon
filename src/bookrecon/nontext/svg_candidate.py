"""Parse a bounded static SVG subset. The model never writes compiler input code."""

import re
from xml.etree import ElementTree as ET

import cv2
import numpy as np

NS = "http://www.w3.org/2000/svg"
TAGS = {
    "svg",
    "g",
    "defs",
    "path",
    "rect",
    "circle",
    "ellipse",
    "line",
    "polyline",
    "polygon",
    "text",
    "tspan",
    "marker",
    "linearGradient",
    "radialGradient",
    "stop",
    "title",
    "desc",
    "clipPath",
}
ATTRS = {
    "width",
    "height",
    "viewBox",
    "x",
    "y",
    "cx",
    "cy",
    "r",
    "rx",
    "ry",
    "x1",
    "y1",
    "x2",
    "y2",
    "points",
    "d",
    "id",
    "transform",
    "stroke",
    "stroke-width",
    "stroke-dasharray",
    "stroke-linejoin",
    "stroke-linecap",
    "stroke-dashoffset",
    "stroke-opacity",
    "stroke-miterlimit",
    "fill",
    "fill-rule",
    "fill-opacity",
    "opacity",
    "color",
    "font-size",
    "font-weight",
    "font-family",
    "font-style",
    "text-anchor",
    "dominant-baseline",
    "alignment-baseline",
    "letter-spacing",
    "dx",
    "dy",
    "marker-start",
    "marker-mid",
    "marker-end",
    "markerWidth",
    "markerHeight",
    "markerUnits",
    "orient",
    "refX",
    "refY",
    "offset",
    "stop-color",
    "stop-opacity",
    "gradientUnits",
    "gradientTransform",
    "preserveAspectRatio",
    "clip-path",
    "version",
    "clip-rule",
    "text-decoration",
}


def declarations(raw):
    for pair in raw.split(";"):
        if not pair.strip():
            continue
        k, v = map(str.strip, pair.split(":", 1))
        if k == "background-color" and v in ("white", "#fff", "#ffffff"):
            continue
        if k not in ATTRS or k in {"id", "viewBox"}:
            raise ValueError("unsupported property")
        yield k, v


def parse_svg(raw, repairs=None):
    """Reject external or executable content. Canonicalize only with an audit trail."""
    if len(raw) > 120000 or re.search(r"<!\s*(?:DOCTYPE|ENTITY)", raw, re.IGNORECASE):
        raise ValueError("unsafe XML or length")
    s = (
        raw.strip()
        .removeprefix("```svg")
        .removeprefix("```xml")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    root = ET.fromstring(s)
    if sum(1 for _ in root.iter()) > 600:
        raise ValueError("too many elements")
    prefix = root.tag.rpartition("}")[0] + "}" if root.tag.startswith("{") else ""
    if prefix and prefix != "{" + NS + "}":
        if repairs is None:
            raise ValueError("unknown namespace")
        repairs.append("canonicalized root namespace")
    classes = {}
    for parent in root.iter():
        for node in list(parent):
            if node.tag != prefix + "style":
                continue
            if len(node) or node.attrib not in ({}, {"type": "text/css"}):
                raise ValueError("unsupported stylesheet")
            css = (node.text or "").strip()
            while css:
                rule = re.match(r"\.([\w-]+)\s*\{([^{}]*)\}", css)
                if not rule or rule[1] in classes:
                    raise ValueError("only simple CSS classes supported")
                classes[rule[1]] = dict(declarations(rule[2]))
                css = css[rule.end() :].strip()
            parent.remove(node)
    ids = set()
    refs = []

    def check(node, depth, in_resource=False):
        tag = node.tag.removeprefix(prefix)
        if depth > 16 or tag not in TAGS or (tag == "svg") != (depth == 0):
            raise ValueError(f"unsupported element {tag}")
        node.tag = tag
        in_resource = in_resource or tag in (
            "defs",
            "marker",
            "clipPath",
            "linearGradient",
            "radialGradient",
        )
        if "class" in node.attrib:
            names = set(node.attrib.pop("class").split())
            if not names.issubset(classes):
                raise ValueError("unknown CSS class")
            for name, props in classes.items():
                if name in names:
                    node.attrib.update(props)
        node.attrib.update(declarations(node.attrib.pop("style", "")))
        if "id" in node.attrib:
            name = node.get("id")
            if name in ids or not re.fullmatch(r"[\w.-]+", name):
                raise ValueError("invalid id")
            ids.add(name)
        for k, v in node.attrib.items():
            if k not in ATTRS or re.search(
                r"[\\{}@;]|(?:data|https?|file|javascript):|/\*", v, re.IGNORECASE
            ):
                raise ValueError(f"invalid SVG attribute {k}")
            if "url" in v.lower():
                ref = re.fullmatch(r"url\(#([\w.-]+)\)", v)
                if not ref or in_resource or tag in ("svg", "g"):
                    raise ValueError("external or nested resource")
                refs.append(ref[1])
        for child in node:
            check(child, depth + 1, in_resource)

    check(root, 0)
    if not ids.issuperset(refs):
        raise ValueError("undefined resource")
    if "viewBox" not in root.attrib:
        root.set("viewBox", f"0 0 {float(root.attrib['width'])} {float(root.attrib['height'])}")
    view = list(map(float, re.split(r"[ ,]+", root.get("viewBox").strip())))
    if (
        len(view) != 4
        or not np.isfinite(view).all()
        or min(view[2:]) <= 0
        or max(map(abs, view)) > 1e6
    ):
        raise ValueError("bad viewport")
    root.set("xmlns", NS)
    root.set("width", str(view[2]))
    root.set("height", str(view[3]))
    return root


def registration(src, render):
    """Translation shared by all drawing objects, preserving topology and scale."""
    h, w = src.shape
    if src.shape != render.shape:
        raise ValueError("shape mismatch")
    radius = max(1, round(min(h, w) * 0.06))

    def ink(im):
        return cv2.GaussianBlur(255 - im, (0, 0), max(1, min(h, w) / 100))

    ref = cv2.copyMakeBorder(ink(src), radius, radius, radius, radius, cv2.BORDER_CONSTANT)
    match = cv2.matchTemplate(ref, ink(render), cv2.TM_CCORR_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(match)
    if peak <= match[radius, radius] + 0.001:
        return 0, 0
    return x - radius, y - radius


def translated(root, dx, dy, w, h):
    _, _, vw, vh = map(float, re.split(r"[ ,]+", root.get("viewBox").strip()))
    if not dx and not dy:
        return
    group = ET.Element("g", transform=f"translate({dx * vw / w} {dy * vh / h})")
    for node in list(root):
        if node.tag not in ("defs", "title", "desc"):
            root.remove(node)
            group.append(node)
    root.append(group)


def refine_circles(root, gray):
    """Fit existing untransformed rings to coherent dark strokes, never add a shape."""
    x0, y0, w, h = map(float, re.split(r"[ ,]+", root.get("viewBox").strip()))
    sy, sx = gray.shape[0] / h, gray.shape[1] / w
    if abs(sy / sx - 1) > 0.02 or "transform" in root.attrib:
        return []
    # Search a narrow band in page pixels. Require support over most angles,
    # so a short arc or a nearby lettering stroke cannot create a ring.
    theta = np.arange(96) * np.pi / 48
    unit = np.column_stack([np.cos(theta), np.sin(theta)])
    changes = []
    for node in root.findall("circle"):
        if "transform" in node.attrib:
            continue
        try:
            a, b, r = (float(node.get(k, "0")) for k in ("cx", "cy", "r"))
        except ValueError:
            continue
        radius = r * sx
        if not 10 <= radius <= min(gray.shape) / 2:
            continue
        origin = np.array([(a - x0) * sx, (b - y0) * sy])
        if not np.isfinite(origin).all() or np.any(abs(origin) > max(gray.shape)):
            continue
        band = min(radius * 0.22, min(gray.shape) * 0.06)
        offsets = np.arange(-band, band + 0.25, 0.5)
        xy = origin + unit[:, None, :] * (radius + offsets[:, None])
        ink = 255 - cv2.remap(
            gray,
            xy.astype(np.float32),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
        usable = (ink.max(1) > 100) & (ink[:, 0] < 70) & (ink[:, -1] < 70)
        if usable.sum() < 0.7 * len(unit):
            continue
        peaks = np.average(ink[usable].astype(float) * offsets, axis=1) / ink[usable].mean(1)
        design = np.column_stack([unit[usable], np.ones(len(peaks))])
        shift = np.linalg.lstsq(design, peaks, rcond=None)[0]
        if (
            np.linalg.norm(shift[:2]) + abs(shift[2]) > band
            or np.median(abs(design @ shift - peaks)) > 1
        ):
            continue
        new = [a + shift[0] / sx, b + shift[1] / sy, r + shift[2] / sx]
        changes.append({"from": [a, b, r], "to": new})
        for k, v in zip(("cx", "cy", "r"), new, strict=True):
            node.set(k, str(round(v, 5)))
    return changes
