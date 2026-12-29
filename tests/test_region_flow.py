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


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("page_width,size,repeat,asset_width", [(260, 10, 3, 52), (380, 12, 6, 70)])
def test_compound_side_real_pdf(tmp_path, side, page_width, size, repeat, asset_width):
    from bookrecon.harness.hierarchical_vlm import enforce_page_hierarchy_constraints
    from bookrecon.harness.page_plan import recover_plan_references
    from bookrecon.ir import PageIR

    Image.new("RGB", (100, 50), "black").save(tmp_path / "panel.png")
    mx, sx = (0, 140) if side == "right" else (100, 0)
    main = "阳光洒满原野大河奔向海洋" + "春夏秋冬" * repeat
    before, after = "林间鸟鸣", "山谷清风"
    rows = [
        ("阳光洒满原野", mx, 0, 120), (before, sx, 0, 80),
        ("大河奔向海洋", mx, 60, 120), (after, sx, 60, 80),
    ]
    page = {"source_fragments": [
        {"id": f"T{i}", "text": text, "confidence": 1, "bbox_bp": [x, y, x+w, y+10]}
        for i, (text, x, y, w) in enumerate(rows, 1)
    ]}
    fig = Figure(path="panel.png", box=(sx, 18, sx+asset_width, 18+asset_width/2), caption="")
    plan = PagePlan.compose(f"@@side-{side} F1\n{main}\n||\n{before}\n{{{{figure}}}}\n{after}\n@@paragraph\n结束",
                            {"F1": fig})
    ir = page_plan_to_ir(plan, source_page=page)
    ir = PageIR.model_validate_json(ir.model_dump_json())
    node = ir.root_nodes[0]
    assert node.column_gutter_pt == 20 and 80 in node.fixed_track_pt
    assert sorted(node.evidence_refs) == ["F1", "T1", "T2", "T3", "T4"]
    assert node.children[int(side == "right")].type == "flow_group"
    assert sum(n.type == "figure_group" for n in ir.iter_nodes()) == 1
    markup = compile_page_ir(ir, figures=plan.figures)
    markup, _, err = enforce_page_hierarchy_constraints(markup)
    assert not err and markup.count("panel.png") == 1
    doc = (
        f'#set page(width: {page_width}pt,height: 310pt,margin:10pt)\n'
        f'#set text(font:"Source Han Serif",size:{size}pt,lang:"zh")\n'
        '#let block-figure(fig:none,width:auto)=align(center,image(fig,width:width))\n' + markup
    )
    path = tmp_path / "grid.typ"
    path.write_text(doc)
    with pdfplumber.open(io.BytesIO(typst.compile(str(path), font_paths=["fonts"]))) as pdf:
        pg, = pdf.pages
        asset, = pg.images
        assert asset["x1"]-asset["x0"] == pytest.approx(asset_width, abs=0.1)
        assert (asset["x0"] < page_width/2) == (side == "left")
        assert "".join(c["text"] for c in pg.chars) == (
            (before+after+main if side == "left" else main+before+after) + "结束")
        assert pg.chars[-1]["top"] > asset["bottom"]
        for c in pg.chars:
            assert (c["bottom"] <= asset["top"] or c["top"] >= asset["bottom"]
                    or c["x1"] <= asset["x0"] or c["x0"] >= asset["x1"])
    sparse = page_plan_to_ir(plan, source_page={"source_fragments": page["source_fragments"][:2]})
    assert asset_width in sparse.root_nodes[0].fixed_track_pt
    bad = plan.model_copy(update={"figures": {}})
    repaired, _ = recover_plan_references(bad)
    assert all(t in repaired.blocks[0].text for t in (before, main, after))
    assert "{{figure}}" not in repaired.blocks[0].text and "||" not in repaired.blocks[0].text


def test_independent_column_boxes_need_two_unique_matches_per_track():
    rows = [("aaaa", 0, 10, 80), ("bbbb", 100, 10, 160), ("cccc", 0, 30, 80), ("dddd", 100, 30, 160)]
    fragments = [
        {"id": f"T{i}", "text": text, "confidence": 1, "bbox_bp": [x, y, x+w, y+10]}
        for i, (text, x, y, w) in enumerate(rows, 1)
    ]
    plan = PagePlan.compose("@@columns\naaaacccc\n||\nbbbbdddd", {})
    ir = page_plan_to_ir(plan, source_page={"source_fragments": fragments})
    assert ir.root_nodes[0].track_weights == [80, 160]
    assert ir.root_nodes[0].column_gutter_pt == 20
    for extra in ({"lines": [{"source_bbox_bp": [0, 10, 80, 20], "is_watermark_artifact": True}]},
                  {"source_fragments": [*fragments, dict(fragments[0], id="T5")]}):
        page = {"source_fragments": fragments, **extra}
        assert "#two-col" in compile_page_ir(page_plan_to_ir(plan, source_page=page))
    fragments[0]["text"] = "cccc"
    fragments[0]["bbox_bp"] = fragments[2]["bbox_bp"]
    assert "#two-col" in compile_page_ir(page_plan_to_ir(plan, source_page={"source_fragments": fragments}))


@pytest.mark.parametrize("lanes,width", [(2, 250), (3, 350)])
def test_column_asset_stacks_and_order(tmp_path, lanes, width):
    from bookrecon.ir import PageIR

    figures = {}
    cells = []
    for i in range(1, lanes+1):
        name = f"panel-{i}.png"
        Image.new("RGB", (80, 40), (i*40, 100, 180)).save(tmp_path/name)
        figures[f"F{i}"] = Figure(path=name, box=(0, 10, 40+i*5, 30), caption="")
        cells.append(f"Top{i}\n{{{{figure F{i}}}}}\nEnd{i}")
    plan = PagePlan.compose("@@columns\n" + "\n||\n".join(cells), figures)
    ir = PageIR.model_validate_json(page_plan_to_ir(plan).model_dump_json())
    text = compile_page_ir(ir, figures=figures)
    assert "{{" not in text
    path = tmp_path/"layout.typ"
    path.write_text(f'#set page(width:{width}pt,height:210pt,margin:10pt)\n'
                    '#let block-figure(fig:none,width:auto)=align(center,image(fig,width:width))\n' + text)
    with pdfplumber.open(io.BytesIO(typst.compile(str(path)))) as pdf:
        pg, = pdf.pages
        assert len(pg.images) == lanes
        assert "".join(c["text"] for c in pg.chars) == "".join(f"Top{i}End{i}" for i in range(1, lanes+1))
        for i, asset in enumerate(pg.images, 1):
            assert asset["x1"] - asset["x0"] == pytest.approx(40+i*5, abs=0.1)
            assert all(c["bottom"] <= asset["top"] or c["top"] >= asset["bottom"]
                       or c["x1"] <= asset["x0"] or c["x0"] >= asset["x1"] for c in pg.chars)


@pytest.mark.parametrize("content", ["a\n||", "a\n||\n@@figure F1", "a\n||\n{{figure F3}}",
                                     "{{figure F1}}\n||\n{{figure F1}}", "a\n||\nb {{figure F1}}"])
def test_reject_incomplete_or_ambiguous_columns(content):
    figures = {"F1": Figure(path="test.png", box=(0, 0, 40, 20), caption="")}
    with pytest.raises(ValueError):
        compile_page_ir(page_plan_to_ir(PagePlan.compose("@@columns\n"+content, figures)), figures=figures)


def test_column_terminator_and_unresolved_figure_are_auditable():
    p = PagePlan.compose("@@columns\nFirst\n||\nLast\n@@\n@@figure\nCaption", {}).separate_figure_text()
    assert p.unbound_assets() == ["B2"]
    assert p.compile().count("Caption") == 1
    assert p.patch("@@B2 paragraph\nCaption").unbound_assets() == []
    with pytest.raises(ValueError, match="Malformed block"):
        PagePlan.compose("@@columns\nFirst\n@@\nOther\n||\nLast", {})
    with pytest.raises(ValueError, match="Malformed block"):
        PagePlan.compose("@@paragraph\nFirst\n@@", {})


def test_column_asset_reservation_survives_recovery():
    from bookrecon.harness.page_plan import recover_plan_references

    figures = {"F1": Figure(path="test.png", box=(0, 0, 40, 20), caption="")}
    plan = PagePlan.compose("@@figure F1\n@@columns\nA\n||\n{{figure F1}}", figures)
    fixed, notes = recover_plan_references(plan)
    assert "dropped_duplicate_figure:F1" in notes
    assert fixed.compile().count("test.png") == 1
