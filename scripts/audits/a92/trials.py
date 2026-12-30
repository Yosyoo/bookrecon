import sys
from pathlib import Path

import pypdfium2 as pdfium

from .scan import read


def trials(root):
    for key in read(root / "split.json"):
        d = root / key
        folder = d / f"flow-{read(d / 'plan.json')['choice']}"
        with pdfium.PdfDocument(folder / "flow.pdf") as pdf:
            for j, page in enumerate(pdf):
                page.render(scale=1.8).to_pil().save(folder / f"trial-{j:03}.png")


if __name__ == "__main__":
    trials(Path(sys.argv[1]))
