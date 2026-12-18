import io

import numpy as np
import pytest
from PIL import Image, features
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

from bookrecon.measure import subpixel


def test_sparse_selection_precedes_rendering(tmp_path, monkeypatch):
    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    for _ in range(8):
        writer.add_blank_page(100, 140)
    writer.write(path)
    calls = []
    original = subpixel.pdfium.PdfPage.render

    def render(self, **kwargs):
        calls.append(1)
        return original(self, **kwargs)

    monkeypatch.setattr(subpixel.pdfium.PdfPage, "render", render)
    pages = list(
        subpixel.iter_native_pages(
            path,
            page_numbers=[8, 3, 6, 6, 1, 0, 12],
            excluded={1},
            max_pages=2,
            fallback_dpi=72,
            auto_dewarp=False,
        )
    )
    assert [entry[0] for entry in pages] == [3, 6]
    assert len(calls) == 2
    assert all(np.all(gray == 255) for _, gray, _, _ in pages)
    assert not list(subpixel.iter_native_pages(path, page_numbers=[]))
    assert not list(subpixel.iter_native_pages(path, max_pages=0))
    assert len(calls) == 2


@pytest.mark.skipif(not features.check("jpg_2000"), reason="needs a JPEG 2000 encoder")
def test_native_jpx_matches_fallback(tmp_path, monkeypatch):
    path = tmp_path / "scan.pdf"
    source = np.indices((800, 600)).sum(axis=0).astype(np.uint8)
    stream = io.BytesIO()
    Image.fromarray(source).convert("RGB").save(stream, format="JPEG2000")
    writer = PdfWriter()
    page = writer.add_blank_page(300, 400)
    obj = DecodedStreamObject()
    obj.set_data(stream.getvalue())
    for key, value in {
        "Type": "XObject",
        "Subtype": "Image",
        "Filter": "JPXDecode",
        "ColorSpace": "DeviceRGB",
    }.items():
        obj[NameObject("/" + key)] = NameObject("/" + value)
    for key, value in {"Width": 600, "Height": 800, "BitsPerComponent": 8}.items():
        obj[NameObject("/" + key)] = NumberObject(value)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/XObject"): DictionaryObject({NameObject("/Scan"): writer._add_object(obj)})}
    )
    content = DecodedStreamObject()
    content.set_data(b"q 300 0 0 400 0 0 cm /Scan Do Q")
    page[NameObject("/Contents")] = writer._add_object(content)
    writer.write(path)
    assert subpixel._simple_jpx_size(page) == (600, 800)
    obj[NameObject("/Mask")] = NameObject("/None")
    assert subpixel._simple_jpx_size(page) is None
    calls = []
    original = subpixel._native_jpx_gray

    def extract(*args):
        gray = original(*args)
        calls.append(gray is not None)
        return gray

    monkeypatch.setattr(subpixel, "_native_jpx_gray", extract)
    fast = next(subpixel.iter_native_pages(path, auto_dewarp=False))[1]
    assert calls == [True]
    monkeypatch.setattr(subpixel, "_native_jpx_gray", lambda *_: None)
    fallback = next(subpixel.iter_native_pages(path, auto_dewarp=False))[1]
    np.testing.assert_array_equal(fast, fallback)
    np.testing.assert_array_equal(fast, source)
