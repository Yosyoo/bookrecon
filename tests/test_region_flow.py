"""Synthetic end-to-end plan, IR and native Typst layout checks."""

import io
from types import SimpleNamespace

import pdfplumber
import pytest
import typst
from PIL import Image, ImageDraw

from bookrecon.glyphs.retrieve import has_font_evidence
from bookrecon.harness.page_plan import Figure, PagePlan, figure_catalog
from bookrecon.harness.text_regions import TextRegion
from bookrecon.ir import page_plan_to_ir
from bookrecon.typst_engine.ir_compiler import compile_page_ir, flow_theme


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("transparent", [True, False])
@pytest.mark.parametrize(("width", "pt", "repeat"), [(240, 9, 18), (270, 10, 23), (320, 11, 31)])
def test_wrapped_stream(tmp_path, side, transparent, width, pt, repeat):
    img = Image.new("RGBA" if transparent else "RGB", (80, 96))
    ImageDraw.Draw(img).ellipse((0, 0, 79, 95), fill="black")
    img.save(tmp_path / "shape.png")
    figs = figure_catalog(
        {"nontext_blocks": [{"asset_path": "shape.png", "bbox_bp": (0, 0, 80, 96)}]}, tmp_path
    )
    prose = "甲乙丙丁，春夏秋冬。" * repeat
    plan = PagePlan.compose(f"@@wrap-{side} F1\n{prose}", figs)
    ir = page_plan_to_ir(plan)
    assert bool(ir.root_nodes[0].exclusion_depths) == transparent
    markup = compile_page_ir(ir, figures=figs)
    assert "#br-wrap(" in markup
    (tmp_path / "assets").mkdir()
    (tmp_path / "shape.png").rename(tmp_path / "assets/shape.png")
    path = tmp_path / "page.typ"
    path.write_text(
        flow_theme() + f"\n#set page(width: {width}pt,height: auto,margin:10pt)\n"
        f'#set text(font:"Source Han Serif",size:{pt}pt,lang:"zh")\n' + markup
    )
    result = typst.compile(str(path), font_paths=["fonts"])
    with pdfplumber.open(io.BytesIO(result)) as doc:
        page = doc.pages[0]
        assert "".join(c["text"] for c in page.chars) == prose
        asset = page.images[0]
        assert (asset["x0"] < 100) == (side == "left")
        assert page.chars[-1]["top"] > asset["bottom"]
        for c in page.chars:
            if c["bottom"] < asset["top"] or c["top"] > asset["bottom"]:
                continue
            if not transparent:
                assert c["x1"] <= asset["x0"] or c["x0"] >= asset["x1"]
            dx = max(c["x0"] - asset["x0"] - 40, asset["x0"] + 40 - c["x1"], 0)
            dy = max(c["top"] - asset["top"] - 48, asset["top"] + 48 - c["bottom"], 0)
            assert (dx / 40) ** 2 + (dy / 48) ** 2 >= 1


def test_caption_and_markup_stay_in_grid():
    f = Figure(path="x.pdf", box=(0, 0, 30, 40), caption="tag")
    plan = PagePlan.compose("@@wrap-left F1\n#lead[甲乙]", {"F1": f})
    src = compile_page_ir(page_plan_to_ir(plan), figures=plan.figures)
    assert "#side-figure" in src and "tag" in src and "#lead[甲乙]" in src


def test_parallel_grid_requires_disjoint_evidence():
    regions = {
        key: TextRegion(
            region_id=key,
            bbox_bp=(x, 0, x + w, 55),
            width_bp=w,
            left_offset_bp=x,
            sample_text=t,
            line_count=3,
        )
        for key, x, w, t in [("R1", 0, 90, "abcd"), ("R2", 103, 182, "efgh")]
    }
    plan = PagePlan.compose("@@columns\nabcd\n||\nefgh", {}, regions)
    grid = page_plan_to_ir(plan)
    assert "90fr, 182fr" in compile_page_ir(grid)
    assert grid.root_nodes[0].evidence_refs == ["R1", "R2"]
    plan.regions["R2"].bbox_bp = (85, 0, 267, 55)
    assert "#two-col" in compile_page_ir(page_plan_to_ir(plan))


def test_sparse_glyphs_skip_unrankable_search():
    entries = {c: SimpleNamespace(ink_fraction=0.2, n_inliers=4) for c in "甲乙丙"}
    assert has_font_evidence(SimpleNamespace(entries=entries))
    entries.pop("甲")
    assert not has_font_evidence(SimpleNamespace(entries=entries))
