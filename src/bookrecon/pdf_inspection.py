"""PDF raster-object inspection for independent vector checks."""

from pathlib import Path

from pypdf import PdfReader


def count_pdf_image_xobjects(pdf_path: str | Path) -> int:
    """Count total raster Image XObjects embedded across all pages of `pdf_path`."""
    rdr = PdfReader(str(pdf_path))
    # Counting image references needs no decoding. A parser failure must not report zero.
    return sum(len(pg.images) for pg in rdr.pages)
