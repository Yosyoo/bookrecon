"""Synthetic checks for shared compilation and retained comparison interfaces."""

from types import SimpleNamespace

import pytest

from bookrecon.harness import hierarchical_vlm as harness
from bookrecon.harness.page_plan import Block, PagePlan, classify_plan_error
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

    monkeypatch.setattr(Block, "compile", forbidden)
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


def test_shared_functions_keep_offline_import_paths():
    from bookrecon import pdf_inspection, punctuation
    from bookrecon.facsimile import native_renderer, stylesheet

    assert native_renderer.count_pdf_image_xobjects is pdf_inspection.count_pdf_image_xobjects
    assert stylesheet.normalize_text_period_style is punctuation.normalize_text_period_style
    assert stylesheet.infer_book_period_style is punctuation.infer_book_period_style


def test_legacy_fit_keeps_scale_and_restores_original_if_no_fit(monkeypatch, tmp_path):
    attempts = []
    state = dict.fromkeys(("pw", "ph", "m_l", "m_r", "m_top", "m_bot", "hdr_asc", "ftr_desc"), 10)
    state.update(is_odd=True, pnum=1, p_work=tmp_path)

    def setup(*args, **kwargs):
        assert kwargs["text_scale"] == kwargs["fig_scale"] == 1.0
        attempts.append(kwargs["micro_scale"])
        return "trial"

    def compile_doc(source, *args, **kwargs):
        return SimpleNamespace(page_count=2, source=source)

    monkeypatch.setattr(harness, "_page_setup_block", setup)
    monkeypatch.setattr(harness, "compile_book_typst", compile_doc)
    chosen, result = harness._fit_legacy_overflow(
        state,
        SimpleNamespace(page_count=2),
        "original",
        allow_micro_fit=True,
        hdr_c="",
        ftr_c="",
        cur_theme_typ="",
        clean_body="",
        full_doc="baseline",
        palette=None,
        ppi=72,
        trace_file=tmp_path / "trace.jsonl",
    )
    assert attempts == [0.97, 0.94, 0.91, 0.88]
    assert chosen == "original" and result.source == "baseline"


@pytest.mark.parametrize("first", ["bench.layout", "ir", "v2_pipeline", "typst_engine.ir_compiler"])
def test_direct_imports_do_not_preload_offline_engine(first):
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys, bookrecon.{first}\n"
                "from bookrecon.harness import run_hierarchical_vlm_harness\n"
                "assert 'bookrecon.facsimile' not in sys.modules"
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


def test_plain_escaping_is_shared_across_tables_and_fallback():
    from bookrecon.harness.table_builder import _escape_typst_cell_text
    from bookrecon.typst_engine.literals import escape_plain_segment

    plain = r"#x[1] $y$ \*"
    expected = r"\#x\[1\] \$y\$ \\\*"
    assert escape_plain_segment(plain) == _escape_typst_cell_text(plain) == expected
    assert harness._build_fallback_page_body({"ref_lines": [plain]}, False).strip() == f"#noindent[{expected}]"
