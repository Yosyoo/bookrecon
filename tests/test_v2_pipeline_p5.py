"""End-to-end P5 test: unified v2-run pipeline S0->S9 with vector horizontal rules & L4 bundle."""

from __future__ import annotations

from pathlib import Path

from bookrecon.bench import BRB_V0_SPECS, build_brb_v0
from bookrecon.v2_pipeline import run_v2_book_pipeline


def test_v2_unified_pipeline_end_to_end(tmp_path: Path):
    """Run S0->S9 end-to-end on a 4-page BRB book and verify all L4 deliverables."""
    bench_dir = tmp_path / "bench"
    spec = BRB_V0_SPECS[0]  # prose_fz_hao5 (has header rules + quotes + body)
    build_brb_v0(bench_dir, num_pages=4, specs=[spec])
    scanned_pdf = bench_dir / spec.book_id / "scanned.pdf"

    out_dir = tmp_path / "v2_out"
    summary = run_v2_book_pipeline(
        scanned_pdf,
        out_dir,
        atlas_max_pages=4,
        decode_max_pages=3,
        refine_pages=[2],
        refine_max_rounds=2,
        dpi=144,
    )

    assert Path(summary["deliverables"]["book_pdf"]).is_file()
    assert Path(summary["deliverables"]["book_program"]).is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "refine/page-0002/review.html").is_file()
    assert (out_dir / "refine/page-0002/loop.jsonl").is_file()

    # Check S2+S3 spec, S4 font, S5+S6 zero-raster compile with detected header rules, S7+S9 refine
    assert summary["s2_s3_spec"]["body_size"]["size_pt"] == 10.5
    assert "FZSSK" in summary["s4_font"]["selected_font"]
    assert summary["s5_s6_compile"]["image_xobjects"] == 0
    assert summary["s5_s6_compile"]["raster_ratio"] == 0.0
    assert summary["s5_s6_compile"]["rules_detected"] >= 1
    assert summary["s7_s9_refine"][0]["final_mdl"] <= summary["s7_s9_refine"][0]["initial_mdl"]
