"""Deterministic E0 designs with known semantics, independent of any scan."""

from random import Random

from bookrecon.ir.book import Band, BookIR, ContentStream, Design, InlineRun, Master, Sheet, Track

FAMILIES = (
    "prose",
    "opener",
    "columns",
    "unequal",
    "aside",
    "wrap",
    "nested",
    "notes",
    "math",
    "table",
    "continuation",
)


def publication(seed: int, family: str, *, edit: bool = False) -> BookIR:
    if family not in FAMILIES:
        raise ValueError(family)
    rng = Random(seed)
    design = Design(
        width=rng.randint(385, 455),
        height=rng.randint(440, 525),
        gutter=rng.randint(10, 16),
        body_size=rng.choice([10, 11]),
        font=rng.choice(["Libertinus Serif", "Libertinus Sans"]),
    )
    body = Track()
    side = Track(weight=rng.uniform(0.6, 0.85))
    art = Track(kind="figure", weight=0.7)

    def row(*cells, weight=1):
        return Band(tracks=list(cells), weight=weight)

    def pair(a, b):
        return [b, a] if seed % 2 else [a, b]

    bands = [row(body)]
    if family == "columns":
        bands = [row(body, body)]
    if family in ("unequal", "aside", "continuation"):
        bands = [row(*pair(body, side))]
    if family in ("wrap", "nested"):
        bands = [row(body, weight=0.5), row(*pair(body, art)), row(body, weight=0.7)]
        if family == "nested":
            bands[-1] = row(*pair(side, body), weight=0.8)
    if family == "table":
        bands = [row(Track(kind="table"), weight=0.55), row(body)]
    sheets = []
    streams = {}
    tables = {}
    chain = []
    chinese = seed % 3 != 0
    for i in range(2 if family == "continuation" else 1):
        keys = []
        for b in bands:
            for t in b.tracks:
                key = f"p{i}r{len(keys)}"
                keys.append(key)
                if t.kind == "table":
                    tables[key] = [["Depth", "Rate"], ["12", "35"], ["24", "37"]]
                if t.kind != "flow":
                    continue
                if family in ("aside", "nested") and t is side:
                    streams["aside"] = ContentStream(
                        role="aside",
                        frames=[key],
                        paragraphs=[
                            [InlineRun(kind="strong", text="Observations")],
                            [InlineRun(text="Record the time and the depth at each stop.")],
                        ],
                    )
                else:
                    chain.append(key)
        sheets.append(
            Sheet(
                master="main",
                frames=keys,
                heading="Coastal fieldwork" if family == "opener" else "",
                bottom_note="Survey log. Readings were taken at low tide. " * rng.randint(1, 4)
                if family == "notes"
                else "",
            )
        )
    # Vary the load with the available text area, without asking the solver
    # where any break should occur. Keep edits independent of the RNG.
    width = design.width - 2 * design.margin
    height = design.height - 2 * design.margin - (len(bands) - 1) * design.gutter
    area = 0
    for b in bands:
        net = width - (len(b.tracks) - 1) * design.gutter
        bh = height * b.weight / sum(item.weight for item in bands)
        area += (
            net
            * bh
            * sum(t.weight for t in b.tracks if t is body or (t is side and "aside" not in streams))
            / sum(t.weight for t in b.tracks)
        )
    advance = (23 if chinese else 21) + (3 if family == "math" else 0)
    capacity = area / (advance * design.body_size * (design.body_size + design.leading))
    count = max(1, round(capacity * len(sheets) * rng.uniform(0.76, 0.94)))
    paragraphs = []
    for i in range(count):
        if i % 4 == 0:
            paragraphs.append([])
        runs = paragraphs[-1]
        runs.append(InlineRun(kind="strong", text=f"{i + 1}. "))
        if edit and i == 0:
            runs.append(
                InlineRun(text="After the wind fell, a new channel opened between the rocks. ")
            )
        if family == "math":
            runs.append(InlineRun(kind="math", text=f"x + {i + 1}"))
        runs.append(
            InlineRun(
                text=(" " if family == "math" and not chinese else "")
                + rng.choice(
                    [
                        "风停以后，岸边的水面渐渐平静下来。",
                        "潮水沿着岩石之间的缝隙退去，露出一片细沙。",
                        "沿岸的浮标随着波浪起伏，远处的船缓慢转向。",
                    ]
                    if chinese
                    else [
                        "Clouds drift over the shore as the waves recede. ",
                        "The shallow pools reflect the sky and the sand. ",
                        "Water flows through the gaps in the rocks. ",
                    ]
                ),
                source_ids=[f"s{i}"],
            )
        )
    streams["body"] = ContentStream(
        paragraphs=paragraphs, frames=chain, balance_last_band=len(sheets) > 1
    )
    return BookIR(
        design=design,
        masters={"main": Master(bands=bands)},
        sheets=sheets,
        streams=streams,
        tables=tables,
    )
