"""Study automatic geometry generation for model-selected region chains."""

import sys
from pathlib import Path

import typst

from bookrecon.ir.experimental_grid import coalesce, partition

from ..a92.scan import read, write
from .render import trial


def build(d, answer, evidence, body_pad=1 / 12, *, graph=None, reserve=None):
    regions = {i: (rect, data) for i, rect, _, data in evidence}
    assets = read(d / "assets.json")
    embedded = {}
    order = [k for s in answer for k in s["order"]]
    if sorted(order) != sorted(regions):
        raise ValueError("missing or repeated region")
    streams = []
    for j, s in enumerate(answer):
        if s["role"] == "embedded":
            key = s["asset"]
            x, y, w, h = assets[key]
            for rid in s["order"]:
                (a, b, c, e), rows = regions.pop(rid)
                if not (x <= a < c <= x + w and y <= b < e <= y + h):
                    raise ValueError("embedded region outside asset")
                embedded.setdefault(key, []).extend(i for i, _ in rows)
            continue
        available = {i for rid in s["order"] for i, _ in regions[rid][1]}
        if not set(s["starts"]).issubset(available):
            raise ValueError("paragraph start outside stream")
        paras = []
        for rid in s["order"]:
            for i, _ in regions[rid][1]:
                if not paras or i in s["starts"]:
                    paras.append([])
                paras[-1].append(i)
        streams.append(
            {
                "name": f"S{j}",
                "role": s["role"],
                "paragraphs": paras,
                "frames": [f"R{i}" for i in s["order"]],
            }
        )
    rects = {f"R{i}": v[0] for i, v in regions.items()}
    for k, (x, y, w, h) in assets.items():
        rects[k] = [x, y, x + w, y + h]
    theme = read(d / "theme.json")
    em = theme["pt"]
    padding = {}
    chains = [s["frames"] for s in streams]
    program = graph.composition.grid if graph else None
    measured = program is not None and program.startswith("auto:")
    if program is not None and not measured:
        from bookrecon.ir.publication import relative_program

        return {
            "tree": relative_program(graph.composition.grid, set(rects)),
            "streams": streams,
            "embedded": embedded,
            "note": read(d / "note.json").get("note"),
        }
    if not measured:
        rects, chains = coalesce(rects, chains, theme["pitch"], em / 4)
    for stream, chain in zip(streams, chains, strict=True):
        stream["frames"] = chain
        for key in chain:
            padding[key] = (em * body_pad, em / 4) if stream["role"] == "body" else (3 * em, em / 2)
            if graph:
                choice = next(
                    v for v in graph.composition.streams if v.order[0] == int(chain[0][1:])
                )
                if choice.style == "upright":
                    padding[key] = (0, em)
                elif choice.style == "formula":
                    # Reserve surrounding whitespace at initial composition, before
                    # seeing a correction. Partition boundaries protect other frames.
                    padding[key] = (3 * em, em / 2)
                elif choice.style == "display":
                    padding[key] = (em * 5, em)
                elif choice.role in ("aside", "note", "running"):
                    padding[key] = (em / 3, em / 2)
                extra = (reserve or {}).get(chain[0], 0)
                if extra:
                    horizontal, vertical = padding[key]
                    dx = 0 if choice.style == "upright" else extra * em
                    padding[key] = (horizontal + dx, vertical + min(extra, 1) * em)
    size = read(d / "ocr.json")["size"]
    if measured:
        from bookrecon.ir.measured_tracks import measured_tracks

        tree = measured_tracks(program[5:], rects, size, em, padding)
    else:
        tree = partition(rects, [0, 0, *size], em * 0.5, padding=padding)
    plan = {"tree": tree, "streams": streams, "embedded": embedded}
    plan["note"] = read(d / "note.json").get("note")
    return plan


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for i in range(len(read(root / "split.json"))):
        d = root / str(i)
        for source, name, pad in (
            ("links", "F", 1 / 12),
            ("relink", "F2", 1 / 12),
            ("edges", "G2", 1 / 12),
            ("neighbors", "H", 1 / 12),
            ("neighbors", "Hwide", 1 / 4),
            ("neighbors", "Hfull", 1 / 2),
        ):
            p = d / source / "answer.json"
            out = d / name
            if not p.exists() or out.exists():
                continue
            out.mkdir()
            try:
                write(
                    out / "proposal.json",
                    build(d, read(p), read(p.parent / "observations.json"), pad),
                )
                report = trial(out)
            except (ValueError, TypeError, KeyError, typst.TypstError) as e:
                report = {"error": str(e)}
            print(out, report)
            write(out / "report.json", report)
