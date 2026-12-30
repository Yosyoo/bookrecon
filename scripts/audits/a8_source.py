"""Private synthetic press. Never import in the inversion process."""

import json
import random
import sys
from io import BytesIO
from pathlib import Path

import pdfplumber
import pypdfium2 as pdfium
import typst

ARTICLES = [
    (
        "Coastal survey report",
        "The river bends across a quiet plain before it reaches the sea. Sand moves between the banks as the tide turns. On the western shore a team of surveyors recorded the depth of water near the channel. Each morning they marked the edge of the marsh and compared the new map with earlier observations. Their measurements reveal how the coast changes during a storm. ",
    ),
    (
        "Inside the observatory",
        "Long before the sun sets the team checks the alignment of the telescope. Clouds sometimes obscure the first stars of the evening. A small mirror sends light to the camera while a computer records the exposure. The observers compare the brightness of several stars over many nights to find distant worlds. Changes in the atmosphere also affect the quality of the images. ",
    ),
]
NOTES = [
    (
        "Field equipment guide",
        "Keep the spare batteries dry. Protect the glass from dust and store each lens in a soft case. Make a list of missing supplies before the next trip. ",
    ),
    (
        "Visitor information desk",
        "The museum opens at nine on weekdays. Tickets include access to the main gallery and the garden. Guided tours begin beside the entrance hall. ",
    ),
]


def fixture(seed, varied=False):
    r = random.Random(seed)
    size = r.choice([9, 10, 11])
    gap = r.randint(11, 19)
    margin = r.randint(16, 25)
    w = r.randint(116, 148)
    side = r.randint(93, 119)
    width = 2 * margin + 2 * w + side + 2 * gap
    h = r.randint(238, 270)
    left = bool(seed % 2)
    columns = [side, w, w] if left else [w, w, side]
    if varied:
        n = r.randint(1, 3)
        body = [r.randint(112, 148) for _ in range(n)]
        columns = [side, *body] if left else [*body, side]
        width = 2 * margin + sum(columns) + gap * n
    main = list(range(2, len(columns) + 1)) if left else list(range(1, len(columns)))
    flows = []
    for role, pool, slots in [
        ("body", ARTICLES, main),
        ("aside", NOTES, [1] if left else [len(columns)]),
    ]:
        title, prose = r.choice(pool)
        if varied:
            if role == "body":
                title = "Forest canopy study"
                prose = "The researchers climbed a tall tree to measure changes in the light available to young shoots. They collected leaves at several heights and compared their colour with the leaves on the ground. Water evaporates slowly in the shade under a branch. After sunset a new team recorded the activity of small animals on the forest floor. "
            else:
                title = "Notes for volunteers"
                prose = "Please arrive before the doors open. Collect a badge and sign the register. Store personal items in a locker before entering the main room. "
        text = title + ". " + prose * ((len(main) + 1) if role == "body" else 2)
        flows.append({"role": role, "columns": slots, "text": text.strip()})
    return {
        "width": width,
        "height": h + 2 * margin,
        "margin": margin,
        "gutter": gap,
        "body_size": size,
        "leading": r.randint(4, 7),
        "columns": columns,
        "streams": flows,
    }


def press(f):
    m = f["margin"]
    gap = f["gutter"]
    widths = f["columns"]
    h = f["height"] - 2 * m
    style = f"""#set text(font:"Libertinus Serif",size:{f["body_size"]}pt,hyphenate:false)
#set par(leading:{f["leading"]}pt,spacing:{f["leading"]}pt,linebreaks:"simple")
"""
    parts = [s["text"].split() for s in f["streams"]]
    pages = []
    while any(parts):
        boxes = {}
        for words, s in zip(parts, f["streams"], strict=True):
            for k in s["columns"]:
                if not words:
                    break
                w = widths[k - 1]
                source = (
                    style + f"#set page(width:{w}pt,height:{h}pt,margin:0pt)\n" + " ".join(words)
                )
                with pdfplumber.open(BytesIO(typst.compile(source.encode()))) as pdf:
                    first = "".join(c["text"] for c in pdf.pages[0].chars).replace(" ", "")
                n = 0
                while len("".join(words[:n])) < len(first) and n < len(words):
                    n += 1
                if not n or "".join(words[:n]) != first:
                    raise ValueError("native split")
                x = m + sum(widths[: k - 1]) + (k - 1) * gap
                boxes[k] = (
                    f"#place(top+left,dx:{x}pt,dy:{m}pt,block(width:{w}pt)[{' '.join(words[:n])}])"
                )
                del words[:n]
        pages.append("\n".join(boxes[k] for k in sorted(boxes)))
    return (
        style
        + f"#set page(width:{f['width']}pt,height:{f['height']}pt,margin:0pt)\n"
        + "\n#pagebreak()\n".join(pages)
    )


def generate(root, start, count, varied=False):
    root.mkdir(parents=True)
    (root / "split.json").write_text(
        json.dumps({"seeds": list(range(start, start + count)), "varied": varied})
    )
    for i in range(count):
        d = root / str(i)
        d.mkdir()
        f = fixture(start + i, varied)
        (d / "truth.json").write_text(json.dumps(f))
        (d / "texts.json").write_text(json.dumps(sorted(s["text"] for s in f["streams"])))
        src = press(f)
        (d / "reference.typ").write_text(src)
        pdf = typst.compile(src.encode())
        (d / "reference.pdf").write_bytes(pdf)
        with pdfium.PdfDocument(pdf) as doc:
            doc[0].render(scale=3).to_pil().save(d / "scan.png")


def calibration(root, dense=False):
    """Independent sample from the same master, with new prose and stable headings."""
    name = "dense" if dense else "aux"
    for d in (p.parent for p in root.glob("*/truth.json")):
        f = json.loads((d / "truth.json").read_text())
        for stream in f["streams"]:
            stream["text"] = (
                stream["text"].split(".")[0]
                + ". "
                + (
                    "In late autumn we walked along the old road towards the lakes. A flock of birds rose above the bare trees. The path curved gently around a low hill before crossing a narrow wooden bridge. From there we watched the clouds reflected in the water. "
                    * (11 if dense else 5)
                    if stream["role"] == "body"
                    else "Remember to bring a pencil and a clean notebook. Record the direction of the wind and the temperature at noon. Check your watch each morning. "
                    * (5 if dense else 3)
                )
            )
            stream["text"] = stream["text"].strip()
        (d / f"{name}.json").write_text(json.dumps(sorted(s["text"] for s in f["streams"])))
        with pdfium.PdfDocument(typst.compile(press(f).encode())) as doc:
            doc[0].render(scale=3).to_pil().save(d / f"{name}.png")


if __name__ == "__main__":
    if sys.argv[2] in {"calibration", "dense"}:
        calibration(Path(sys.argv[1]), sys.argv[2] == "dense")
    else:
        generate(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), "--varied" in sys.argv)
