"""PDF raster-object inspection shared by evaluation and the offline renderer."""

from pathlib import Path

from pypdf import PdfReader


def count_pdf_image_xobjects(pdf_path: str | Path) -> int:
    """Count total raster Image XObjects embedded across all pages of `pdf_path`."""
    rdr = PdfReader(str(pdf_path))
    total = 0
    for pg in rdr.pages:
        try:
            total += len(list(pg.images))
        except Exception:  # noqa: BLE001, S110
            pass
    return total
