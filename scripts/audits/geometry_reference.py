"""Synthetic geometric reference. No BookIR, compiler macros or candidate PDF."""

import unicodedata
from dataclasses import dataclass
from io import BytesIO
from random import Random

import pdfplumber
import typst


@dataclass(frozen=True)
class Scene:
    width: int
    height: int
    margin: int
    gap: int
    split: int
    band: int
    mirror: bool
    size: int
    words: tuple[tuple[str, str], ...]


def scene(seed, edit):
    rng = Random(seed)
    cjk = seed % 2 == 1
    choices = [
        "Quiet",
        "tides",
        "leave",
        "small",
        "pools",
        "near",
        "the",
        "coast",
        "harbor",
        "sand",
        "rocks",
        "water",
    ]
    chars = "晨光照在海面远处的渔船慢慢驶向港口波浪拍打岩石潮汐流过小河"
    words = []
    for i in range(550 if cjk else 235):
        text = rng.choice(chars) if cjk else rng.choice(choices) + " "
        words.append(("strong" if i % 13 == 0 else "text", text))
    if edit == "insert":
        words[7:7] = [
            ("strong", w)
            for w in ("潮水退去露出细沙" * 11 if cjk else ["Wind ", "turns ", "west. "] * 12)
        ]
    if edit == "delete":
        del words[len(words) // 4 : len(words) * 3 // 4]
    return Scene(
        rng.randint(338, 376) + (42 if edit == "wider" else 0),
        rng.randint(265, 300),
        18,
        10,
        rng.randint(38, 58),
        rng.randint(30, 47),
        bool((seed // 2) % 2),
        9 + seed % 3,
        tuple(words),
    )


def geometry(s):
    """Analytic boxes in trim coordinates for a three-frame path around a panel."""
    x = y = s.margin
    w = s.width - 2 * x
    h = s.height - 2 * y
    left = (w - s.gap) * s.split / 100
    right = w - s.gap - left
    top = (h - s.gap) * s.band / 100
    lower = h - s.gap - top
    narrow = (right if s.mirror else left) * 0.6 - 0.6 * s.gap
    wide = right if s.mirror else left
    offset = x + left + s.gap if s.mirror else x
    sibling = (x if s.mirror else x + left + s.gap, y, left if s.mirror else right, h)
    frame = (offset, y, narrow, top)
    lower_box = (offset, y + top + s.gap, wide, lower)
    art = (offset + narrow + s.gap, y, wide - narrow - s.gap, top)
    return ([sibling, frame, lower_box] if s.mirror else [frame, lower_box, sibling]), art


def normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def literal(words):
    return "".join(f"#strong[{w}]" if kind == "strong" else w for kind, w in words)


def reference(s):
    """Native pagination on one miniature sheet per region determines consumption.
    Recompose those independent blocks at frame origins, never at line positions.
    """
    style = f"""#set text(size: {s.size}pt, font: ("Libertinus Serif","Songti SC","Source Han Serif CN"), hyphenate: false)
#set par(leading: 5pt, spacing: 5pt, linebreaks: "simple")
"""
    base = style + f"#set page(width: {s.width}pt,height: {s.height}pt,margin: 0pt)\n"
    boxes, (ax, ay, aw, ah) = geometry(s)
    pages = []
    remaining = s.words
    while remaining:
        start = len(remaining)
        page = [
            f'#place(top+left,dx:{ax}pt,dy:{ay}pt,rect(width:{aw}pt,height:{ah}pt,fill:rgb("a2c9cd")))'
        ]
        for x, y, w, h in boxes:
            if not remaining:
                break
            probe = style + f"#set page(width:{w}pt,height:{h}pt,margin:0pt)\n" + literal(remaining)
            with pdfplumber.open(BytesIO(typst.compile(probe.encode()))) as doc:
                first = normalized("".join(c["text"] for c in doc.pages[0].chars))
            prefix = ""
            n = 0
            while len(prefix) < len(first):
                prefix += normalized(remaining[n][1])
                n += 1
            if prefix != first or not n:
                raise ValueError("reference split a protected span")
            page.append(
                f"#place(top+left,dx:{x}pt,dy:{y}pt,block(width:{w}pt)[{literal(remaining[:n])}])"
            )
            remaining = remaining[n:]
        assert len(remaining) < start
        pages.append("\n".join(page))
    return base + "\n#pagebreak()\n".join(pages)
