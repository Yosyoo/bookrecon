import io

import pdfplumber
import pytest
import typst

from bookrecon.harness.page_plan import PagePlan
from bookrecon.ir import page_plan_to_ir
from bookrecon.ir.marginalia import measure_strips
from bookrecon.typst_engine.ir_compiler import compile_page_ir


def sample(x, size):
    return {
        "width_bp": 300,
        "height_bp": 420,
        "source_fragments": [
            {"id": "T1", "bbox_bp": (x, 70, x + size, 70 + 4 * size), "text": "云海山河"},
            {"id": "T2", "bbox_bp": (x, 70 + 5 * size, x + size, 70 + 6 * size), "text": "23"},
        ],
    }


@pytest.mark.parametrize(("side", "x", "size"), [("right", 272, 11), ("left", 18, 8)])
def test_marginalia_flow_is_separate(side, x, size):
    source = sample(x, size)
    normal = PagePlan.compose("@@paragraph\nMain", {})
    assert not page_plan_to_ir(normal, source_page=source).margins
    plan = PagePlan.compose(f"@@margin-{side}\n云海山河||23\n@@paragraph\nMain", {})
    ir = page_plan_to_ir(plan, source_page=source)
    assert ir.margins[0].evidence_refs == ["T1", "T2"]
    body = compile_page_ir(ir)
    setup = "#set page(width: 300pt,height: 420pt,margin: (left:60pt,right:59pt,top:55pt,bottom:57pt))\n"
    setup += '#set text(font: ("Libertinus Serif","Songti SC","PingFang SC"))\n'
    with pdfplumber.open(io.BytesIO(typst.compile((setup + body).encode()))) as pdf:
        (page,) = pdf.pages
        chars = [c for c in page.chars if c["text"] in "云海山河23"]
        assert "".join(c["text"] for c in chars) == "云海山河23"
        assert all(abs((c["x0"] + c["x1"]) / 2 - x - size / 2) < size for c in chars)
        assert len({round(c["top"]) for c in chars}) == 5
        assert not page.images
    with pytest.raises(typst.TypstError):
        typst.compile((setup.replace("60pt", "12pt").replace("59pt", "12pt") + body).encode())


def test_no_margin_without_clearance_or_unique_track():
    assert not measure_strips(sample(50, 10), 60, 60)
    page = sample(20, 10)
    page["source_fragments"] += sample(40, 10)["source_fragments"]
    assert not measure_strips(page, 60, 60)
    plan = PagePlan.compose("@@margin-left\n山水\n@@paragraph\nMain", {})
    with pytest.raises(ValueError, match="margin strip"):
        page_plan_to_ir(plan, source_page=page)
