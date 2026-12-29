"""Synthetic checks for shared compilation and independent imports."""

from types import SimpleNamespace

import pytest

from bookrecon.harness import hierarchical_vlm as harness
from bookrecon.harness.page_plan import PagePlan, classify_plan_error
from bookrecon.ir import page_plan_to_ir
from bookrecon.typst_engine.ir_compiler import compile_page_ir


@pytest.mark.parametrize("body", ["a+b", "#mitex(`a+b`)", "#mi( `a+b` )"])
def test_equation_has_one_representation(body, monkeypatch):
    plan = PagePlan.compose(f"@@equation\n{body}", {})
    assert plan.blocks[0].text == "a+b"
    assert (
        plan.compile().strip() == compile_page_ir(page_plan_to_ir(plan)).strip() == "#mitex(`a+b`)"
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Evidence and formula edits must not recompile a legacy block")

    monkeypatch.setattr(PagePlan, "compile", forbidden)
    assert plan.evidence()["formulas"] == [{"id": "B1.M1", "display": True, "latex": "a+b"}]
    assert plan.patch("@@B1.M1 latex\nx").evidence()["formulas"][0]["latex"] == "x"


@pytest.mark.parametrize("bad", ["#mitex(`a`) trailing", "#mitex(` `)", '#mitex("a")', "a`b"])
def test_bad_equation_rejected_before_candidate_selection(bad):
    with pytest.raises(ValueError) as exc:
        PagePlan.compose(f"@@equation\n{bad}", {})
    assert (
        classify_plan_error(exc.value, stage="compose", round_num=1).code
        == "invalid_equation_latex"
    )


def test_literal_listing_cannot_be_patched_as_math():
    plan = PagePlan.compose("@@code\n#mi(`a`)", {})
    assert plan.evidence()["formulas"] == []
    with pytest.raises(ValueError, match="Unknown formula"):
        plan.patch("@@B1.M1 latex\nb")



@pytest.mark.parametrize("first", ["bench.layout", "ir", "v2_pipeline", "typst_engine.ir_compiler"])
def test_direct_imports_are_cycle_free(first):
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import bookrecon.{first}\n"
                "from bookrecon.harness import run_hierarchical_vlm_harness\n"
                "assert callable(run_hierarchical_vlm_harness)"
            ),
        ],
        check=True,
    )


def test_assembly_requires_a_selected_candidate_and_stable_pagination(tmp_path, monkeypatch):
    state = {"pnum": 1, "best_body": None, "best_setup": "", "best_tel": SimpleNamespace(page_count=1)}
    with pytest.raises(RuntimeError, match="No compilable candidate"):
        harness._assemble_selected_pages([state], "", None, tmp_path, 72)
    state["best_body"] = "body"
    monkeypatch.setattr(
        harness, "compile_book_typst", lambda *a, **kw: SimpleNamespace(page_count=2, page_images=["a", "b"])
    )
    with pytest.raises(RuntimeError, match="Assembly changed pagination"):
        harness._assemble_selected_pages([state], "", None, tmp_path, 72)


def test_table_cells_escape_plain_text():
    from bookrecon.harness.table_builder import _escape_typst_cell_text
    from bookrecon.typst_engine.literals import escape_plain_segment

    plain = r"#x[1] $y$ \*"
    expected = r"\#x\[1\] \$y\$ \\\*"
    assert escape_plain_segment(plain) == _escape_typst_cell_text(plain) == expected


def test_theme_containers_are_markup_with_stable_patch_ids():
    plan = PagePlan.compose(
        "@@paragraph\nText\n@@example-block(bottom-rule: true)[\nNew\n]\n@@theorem-inline R3\nResult", {}
    )
    assert [b.role for b in plan.blocks] == ["paragraph", "rich", "rich"]
    assert plan.blocks[1].text == "#example-block(bottom-rule: true)[New]"
    assert plan.blocks[2].refs == ["R3"] and plan.blocks[2].text == "#theorem-inline[Result]"
    assert plan.patch("@@B2 example-block[\nChanged\n]").blocks[1].text == "#example-block[Changed]"
    quoted = plan.patch("@@B3 blockquote R3\n#noindent[Words]")
    assert quoted.blocks[2].text == "#blockquote[#noindent[Words]]"
    for raw in ["@@unknown[\ntext]", "@@example-block[\ntext", "@@example-block(code: true)[\ntext]"]:
        with pytest.raises(ValueError):
            PagePlan.compose(raw, {})
