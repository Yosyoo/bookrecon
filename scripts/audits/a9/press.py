"""Generate disjoint physical evidence, known unpositioned prose and private targets."""

import json
import random
import sys
from pathlib import Path

import pypdfium2 as pdfium
import typst

from ..a8_source import fixture, press

BODY = [
    "At dawn the boats crossed the lake in silence. A fisherman lowered a net from the bow.",
    "The oldest bridge joined the market to a village where every house faced the hills.",
    "A cool current moved through the lower basin and shifted the floating buoys to the west.",
    "Long shadows spread over the water while the crew brought their instruments back to shore.",
    "For a century maps have shown a narrow path between two groups of willow trees.",
    "Rain in the eastern valley reached the plains several days after the storm had passed.",
]
SIDE = [
    "Use a soft pencil for the daily record. Store completed sheets in the archive.",
    "Visitors must leave their bags in the lockers near the entrance.",
    "Please return all borrowed equipment before the office closes.",
    "Questions from members can be submitted in writing to the editor.",
]


def create(root, start, count, pool=6):
    root.mkdir(parents=True)
    seeds = list(range(start, start + count))
    (root / "split.json").write_text(
        json.dumps(
            {
                "seeds": seeds,
                "pool": pool,
                "random_seed": 2781,
                "edits": ["base", "body", "aside", "wider"],
                "scale": 3,
            }
        )
    )
    for i, seed in enumerate(seeds):
        d = root / str(i)
        d.mkdir()
        rng = random.Random(seed)
        f = fixture(seed, True)
        for j in range(pool + 1):
            for s in f["streams"]:
                body = s["role"] == "body"
                title = "Notes on navigation" if body else "Information for readers"
                sentences = BODY if body else SIDE
                length = (
                    (5 * len(s["columns"]) if body else 4)
                    if j == 0
                    else rng.randint(2, 12 if body else 7)
                )
                s["text"] = title + ". " + " ".join(rng.choices(sentences, k=length))
            pdf = typst.compile(press(f).encode())
            if j == 0:
                (d / "truth.json").write_text(json.dumps(f))
                (d / "reference.pdf").write_bytes(pdf)
            stem = "scan" if j == 0 else f"aux{j}"
            with pdfium.PdfDocument(pdf) as doc:
                doc[0].render(scale=3).to_pil().save(d / f"{stem}.png")
            (d / f"{stem}.json").write_text(json.dumps(sorted(s["text"] for s in f["streams"])))


if __name__ == "__main__":
    create(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
