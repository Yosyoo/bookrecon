# AGENTS.md — BookRecon Collaborator Guide

This repository implements **BookRecon** (only production engine `hierarchy`), an evidence-preserving scanned-book layout inversion and Typst reconstruction system targeting fully vector output. Read this guide before modifying code, prompts, or models.

---

## 1. Core Architectural Principle (Read First)

BookRecon follows a **whole-book hierarchy-constrained reconstruction** pipeline (`bookrecon run`) — NOT pixel-diff local fitting and NOT per-line coordinate tracing:

1. **Stage 0 — Objective Physical & Visual Metrology (Deterministic Code + Lightweight CPU ONNX)**:
   - **Preventive curvature-gated dewarping** ([measure/dewarp.py](src/bookrecon/measure/dewarp.py)): **image preprocessing is out of core research scope** (assume well-preprocessed scans from mature tools); `dewarp.py` acts purely as a preventive safeguard — a ~3ms quadratic baseline sagitta gate bypasses flat scans untouched (0 pixel loss) and invokes official Apache-2.0 `UVDoc` CPU ONNX (`models/uvdoc/uvdoc.onnx`, ~90ms/page) only when spine curvature is severe and drops by ≥ 15% post-dewarp.
   - **Whole-book layout census** ([spec/book_census.py](src/bookrecon/spec/book_census.py)): fast strided scan across the entire PDF to infer printed odd/even parity, mirrored margins, header/footer geometry, and stratified exemplar pages.
   - **25-class layout detection & visual heading tiers** ([nontext/layout.py](src/bookrecon/nontext/layout.py), [harness/page_metrology.py](src/bookrecon/harness/page_metrology.py)): `PP-DocLayoutV3` (`rapid-layout` ONNX, ~0.28s/page CPU) runs across both target pages and whole-book exemplars to separate titles, headers, footers, folios, `footnote` vs `vision_footnote` (source notes), captions, `display_formula`, `formula_number`, `toc` (`content`), `reference`, `aside_text`, and decorative `seal`/`header_image` stamps; unsupervised cross-page heading height clustering (`cluster_book_heading_tiers`, inspired by `relevel_titles`) feeds objective visual heading tiers to Stage 1.
   - **Master header logo & running-header consensus** ([harness/master_ornament.py](src/bookrecon/harness/master_ornament.py)): pools whole-book exemplars + target pages to detect cross-page recurring `header_image` emblems (recurrence ≥ 55% + NCC ≥ 0.65), median-fuses them to suppress noise, traces 2-layer transparent pure-vector SVGs (`0` raster XObjects) bound once into `book_theme.typ`, isolates header OCR from logo glyphs and body lines, and clusters same-parity headers by edit distance.
   - **Deterministic CJK font & weight classification** ([glyphs/font_detector_onnx.py](src/bookrecon/glyphs/font_detector_onnx.py), [glyphs/font_catalog.py](src/bookrecon/glyphs/font_catalog.py)): `YuzuMarker.FontDetection` ONNX (6,150-class CJK font classifier, CPU) votes book-wide per-role scripts (`body`, `heading`, `header`, `footnote`, `source_note`, `caption`, `quote` — supplemented by whole-book exemplar `PP-DocLayoutV3` role crops) and per-line font classes; automatically upgrades single-weight Heiti heading fonts to multi-weight true-bold Heiti when bold headings are confirmed.
   - **Local mathematical formula recognition & native LaTeX rendering** ([content/formula_onnx.py](src/bookrecon/content/formula_onnx.py), [typst_engine/compiler.py](src/bookrecon/typst_engine/compiler.py)): `PP-FormulaNet_plus-M` ONNX (CPU, ~200–680ms/formula) transcribes `PP-DocLayoutV3` `display_formula` regions into high-accuracy LaTeX drafts rendered natively inside Typst 0.15 via **`@preview/mitex:0.2.6`** (`#mi(...)` / `#mitex(...)`, ~105ms cached; disable/fallback via `BOOKRECON_DISABLE_MITEX=1`).
   - **Text, line-grid & 2D table metrology** ([glyphs/atlas.py](src/bookrecon/glyphs/atlas.py), [measure/subpixel.py](src/bookrecon/measure/subpixel.py), [harness/page_metrology.py](src/bookrecon/harness/page_metrology.py)): `RapidOCR` (`PP-OCRv6 small` default; configurable via `BOOKRECON_OCR_TIER=small|hybrid|medium|tiny`), S2/S3 subpixel body size/pitch/tracking, dynamic per-font Typst line-box height probing (`measure_typst_linebox_ratio` — zero hardcoded font-height constants), per-role quote line-grid (`_measure_indent_quote_line_grid`), 2D period topology (`．` vs `。`), 2D grid-line complex table sub-inspector ([harness/table_builder.py](src/bookrecon/harness/table_builder.py)) with exact measured column-width ratios, 1-divider `open_sides` detection, pixel-measured cell glyph font sizing (`_measure_table_cell_font_pt`) + area-density guard, and pure-vector diagram reconstruction ([nontext/reconstruct.py](src/bookrecon/nontext/reconstruct.py)).

2. **Book design and style evidence**. Use actual multimodal VLM inference over exemplars, whole-book measurements and source crops. Preserve the evidence behind template assignments, role fonts and the shared Typst theme. Reuse a frozen theme only within its declared book, model and input scope. Keep held-out target pages separate from calibration when claiming blind evaluation.

3. **Semantic page composition**. The default path maps VLM `PagePlan` blocks through `page_plan_to_ir` into `PageIR`. Use `compile_page_ir`, the shared Typst theme and the existing solver. Keep asset and source-region references stable across edits. Validate the same formula representation at input, compilation and evidence export. Keep style locks and paragraph constraints scoped to their intended roles.

4. **Verification and repair**. Inspect clean scan/render pairs including spill pages. Return exact compiler diagnostics. Require independent content, geometry, typography, graphics and visual checks on the final assembled PDF. Check `quality.json`, `verification.json`, page telemetry and the trace. Record missing checks as unknown. Diagnose overflows, omitted content and retained bitmaps under strict-vector. Distinguish PDF creation, verification completion and acceptance. Preserve failed trials and report retries separately.

Preserve `enforce_page_hierarchy_constraints`. Reject page-local style overrides and negative vertical spacing. Keep non-body regions and hanging or leader rows outside body indentation forcing. Use symmetric blockquote checks. Preserve CJK and Latin recall checks, and keep text and figure scaling at 1.0 during overflow repair.

### Complex layouts

- Keep Typst as the only production typesetter. Extend the existing IR, compiler and theme. Model independent regions, continuous content streams and spatial relationships separately. Let the VLM interpret ambiguous reading order, grouping and wrap intent. Derive dimensions from measured evidence and use Typst to measure actual fit.
- Prefer native flow, nested grids, unequal tracks and spans. Reserve anchored placement for independent regions, with explicit clearance. Preserve editable paragraphs. Do not trace source lines or glyph coordinates, pre-split text by hand, or shrink fonts and illustrations to hide overflow.
- The hierarchy path supports measured parallel tracks and one-sided CJK plain-text flow through `FigureGroupNode` and `typst_engine/flow.typ`. Use `side-left/right` for parallel rich text and `wrap-left/right` for a single continuous plain paragraph. Opaque figures require a rectangular exclusion. Arbitrary frame chains and rich-text contour flow remain research directions. The [synthetic macro demonstration](examples/typst-layout/demo.typ) does not establish production integration or successful scan inversion. Test synthetic variants with changed widths, sides, fonts and text lengths. Check extracted text order, missing or duplicated spans, collisions, overflow and image objects. Then evaluate unseen books with real VLM inference. Never present manual structure replay as an end-to-end result.

The [legacy audit](docs/LEGACY_AUDIT.md) tracks shared dependencies and unreferenced candidates.

The VLM selects independent upright margin strips from measured candidates. Keep the entire strip editable, check clearance under solver changes and preserve its evidence in PageIR. Never iterate over glyphs to force their coordinates. Retain separate tests for horizontal digit groups, both page sides, ambiguous strips and overflow.

### Candidate selection and evidence

- Keep figure IDs and text region IDs separate. Reserve valid asset references before recovering unknown IDs. Preserve prose through reference repairs. Synchronize recovered figures with the editable plan, and export the selected IR only.
- Compare missing identities and multiplicities across candidates, including repeated text. Run the content guard in the actual Typst solver. Keep a content-restoring spill as a diagnostic candidate. Test both candidate orders and reject substitutions that hide new omissions behind equal counts.
- Preserve the outer region when deriving inner tracks. Require independent source lines, unique cell matches and shared gutter evidence within that region. Keep the equal-width fallback when evidence is insufficient. Offer parallel recovery only for an unambiguous neighbour and compare both rendered variants.
- Audit the final PDF using each source page’s output range, including spills. A PNG pixel match establishes asset presence only. Check placement, duplication, occlusion and strict-vector policy separately. Report OCR omissions, invalid plans, model retries, visual verification and delivery status independently.
- Check `page_verified`, `figure_binding_trial` and `fresh_composition` events in `hierarchy_typst/trace.jsonl` alongside `solver_trace.jsonl`. A retry after majority text loss uses the existing round budget. Compare frozen inputs and identify any calibration overlap before making generalization claims.

### Mandatory live vision and publication policy

- Use `bookrecon run` or `bookrecon heldout`. Never restore an offline reconstruction engine, OCR transcript fallback, synthetic production response, cached page answer or selectable compatibility renderer. Only real multimodal inference can select page semantics. Keep OCR, optional ONNX, the vector drawing helpers and local verification available for measurement and diagnostics.
- Fail explicitly on unavailable vision. Reject truncated output before parsing. Retry invalid plans and quality defects within the configured budget. Keep all failed attempts. Never let an unverified candidate become a public PDF or an accepted Studio download.
- A diagnostic PDF belongs under `hierarchy_typst/`. Publish top-level `book.pdf` and `book.typ` only after matching the assembled digest, output ranges, content, geometry, typography, graphics and visual checks. Unknown checks block acceptance. A completed heldout run can fail acceptance.
- Freeze calibration before opening target pages. Reuse only versioned book-scoped measurement and style evidence. Do not transfer target plans or target-derived cross-page statistics. Keep private requests, responses, source scans, and historical trials out of Git. Test transport stubs are allowed only in isolated unit tests.

---

## 2. Hard Engineering Boundaries (Must Follow)

### Code vs. VLM Responsibility Boundary
- **Deterministic code locks ONLY cross-book physical/grammatical invariants**: trim size, mirrored margins, optical body/quote line pitch & tracking, paragraph-level `2em`/`0em` indentation, 2D period inner-hole topology, 2D table grid lines, ONNX pixel font classification, master vector logos, and valid Typst syntax.
- **Ambiguous local semantic features belong to the VLM (soft hints ONLY, never unconditional hard overrides)**: e.g., whether horizontal body rules belong to `#example-block` vs. three-line tables vs. section dividers; whether circled markers (`①②③`) are footnotes vs. inline prose lists; reading order & spatial wrap topology.

### Scope Boundary: Preprocessed Scans Assumed
- Scan image preprocessing (cropping, deskewing, shadow/bleed-through removal, dewarping) is **outside core research scope** — assume input scans are already well-preprocessed by mature tools (e.g., ScanTailor, OCRmyPDF, PaddleOCR `DocPreprocessor`). Do NOT spend engineering effort building custom image enhancement algorithms; keep `dewarp.py` strictly as a preventive zero-loss safeguard.

### Zero-Overfitting Rule
- **NEVER** put specific book titles, author names, chapter names, figure/table numbers, concrete test sentences, or sample-specific OCR garbles anywhere in `src/bookrecon/` (code, regexes, comments, fallback samples, or prompts).
- All active VLM prompts live in ONE centralized file: [src/bookrecon/harness/prompts.py](src/bookrecon/harness/prompts.py). Keep them concise, role-abstract, and example-free.
- Any new rule or heuristic must be grounded in universal typographic geometry or syntax and covered by a unit test using synthetic data.

### Optional measurement models
- All optional local ONNX weights live under gitignored `models/` and **must** degrade gracefully (`return None` / `{}` / `[]`) when missing or disabled via env vars:
  - `models/yuzumarker-font-detection/` (`font-detector.onnx` + `font-labels-ex.json`) — override/disable via `BOOKRECON_FONT_ONNX_DIR`
  - `models/pp-formulanet-plus-m/` (`pp_formulanet_plus_m.onnx` + `tokenizer.json`) — override/disable via `BOOKRECON_FORMULA_ONNX_DIR`
  - `models/uvdoc/` (`uvdoc.onnx`, Apache 2.0 `PaddlePaddle/UVDoc_onnx`) — override/disable via `BOOKRECON_UVDOC_ONNX_DIR` / `BOOKRECON_DISABLE_DEWARP=1`
  - `models/PaddleOCR-VL-*/` (optional local VL, auto-discovers highest version via `default_vl_model_dir()`) — override via `BOOKRECON_VL_MODEL_DIR`
  - `@preview/mitex:0.2.6` (Typst WASM LaTeX math) — disable/fallback via `BOOKRECON_DISABLE_MITEX=1`
- Never require GPU, `paddlepaddle`, or `torch` for the core pipeline or test suite.

### Secret & Repo Hygiene
- **NEVER** hardcode, log, echo, or commit API keys, tokens, or credentials in any tracked file, scratch script, or commit message. Inject VLM credentials exclusively via environment variables (e.g., `BOOKRECON_VLM_API_KEY`).
- Do not commit generated artifacts under `results/`, `models/`, or temporary scratch files.

---

## 3. Repository Map

| Path | Role |
| --- | --- |
| `src/bookrecon/discovery/`, `design/`, `evidence/` | Page templates, style inference and source provenance |
| `src/bookrecon/harness/page_plan.py`, `src/bookrecon/ir/` | Semantic edits, region references and typed layout nodes |
| `src/bookrecon/typst_engine/ir_compiler.py`, `src/bookrecon/solver/` | Compile and evaluate layout candidates |
| `src/bookrecon/ir/spatial.py`, `typst_engine/flow.typ` | Neighbour evidence, measured tracks and native paragraph flow |
| `src/bookrecon/harness/figure_verify.py` | Executed PDF forms and lossless PNG verification |
| `src/bookrecon/verification/`, `src/bookrecon/quality.py` | Feedback routing, final checks and delivery status |
| `src/bookrecon/studio/` | Local workbench |
| `src/bookrecon/v2_pipeline.py` | End-to-end CLI/API pipeline orchestrator |
| `src/bookrecon/cli.py` | Typer CLI (`bookrecon doctor`, `run`, `studio`, stage subcommands) |
| `src/bookrecon/harness/hierarchical_vlm.py` | Core Stage 1–3 engine: `BookHierarchySpec`, `book_theme.typ` compiler, constraints, QA loop |
| `src/bookrecon/harness/prompts.py` | Centralized zero-overfit VLM prompts & theme API docs |
| `src/bookrecon/harness/page_metrology.py` | Per-page reference manifest, paragraph indent truth, rule/header/footer metrology |
| `src/bookrecon/harness/master_ornament.py` | Cross-page master vector SVG header logo extractor & running-header consensus |
| `src/bookrecon/harness/table_builder.py` | 2D grid-line complex table sub-inspector & deterministic occupancy-matrix repair |
| `src/bookrecon/glyphs/font_detector_onnx.py` | `YuzuMarker.FontDetection` CPU ONNX per-role & per-line CJK font classifier |
| `src/bookrecon/glyphs/font_catalog.py` | Multi-script font catalog discovery, specimen sheet rendering, ONNX + MLLM arbitration |
| `src/bookrecon/content/formula_onnx.py` | `PP-FormulaNet_plus` CPU ONNX display-formula LaTeX recognizer |
| `src/bookrecon/measure/dewarp.py` | Curvature-gated `UVDoc` CPU ONNX curved-page dewarping (~3ms flat skip) |
| `src/bookrecon/nontext/layout.py` | `PP-DocLayoutV3` 25-class ONNX wrapper & canonical role mapping |
| `src/bookrecon/nontext/reconstruct.py` | Pure-vector 2-layer gray+black diagram reconstruction & caption trimming |
| `src/bookrecon/spec/book_census.py` | Fast whole-book census, printed odd/even parity inversion, stratified exemplars |
| `src/bookrecon/typst_engine/` | In-process Typst 0.15 compiler (`compiler.py`), LaTeX-to-Typst math (`math_conv.py`), palette |
| `tests/test_whole_book_v15.py` | Primary v15 regression suite (census, tables, vectors, ONNX font/formula, master logo, line-grid) |

---

## 4. Development & Verification Commands

Use the project virtualenv (`.venv`, Python 3.12, `uv`-managed):

```bash
# Check toolchain, fonts, and optional local ONNX/VL weights
.venv/bin/bookrecon doctor

# Lint (must pass with 0 errors before every commit)
.venv/bin/ruff check src/ tests/

# Run full automated test suite
.venv/bin/pytest tests/ -q

# Candidate conservation, region binding and real Typst flow
.venv/bin/pytest tests/test_content_conservation.py tests/test_region_flow.py -q

# Fast targeted v15 suite
.venv/bin/pytest tests/test_whole_book_v15.py -q
```

### Pre-Commit Checklist
1. `.venv/bin/ruff check src/ tests/` → 0 errors.
2. `.venv/bin/pytest tests/ -q` → 100% pass (including offline fallback tests when ONNX env vars point to nonexistent paths).
3. Verify zero sample-specific leaks in `src/bookrecon/` and zero secrets in `git diff`.
4. When evaluating visual quality on real books, always inspect the actual side-by-side `compare-p*.png` renders (font family/weight, indentation, line breaks, headers/logos, footnotes, source notes, figures, tables) rather than relying solely on scalar metrics.

---

## 5. Known Boundaries & Open Directions

The primary target remains horizontal Simplified Chinese books. The [README regression summary](README.md) records known failures. Treat cross-book validation and synthetic compiler checks as separate evidence.

1. Track paragraphs, captions, notes, formulas and figures independently of model output. Diagnose missing or duplicated content before optimizing fit. Candidate selection cannot restore material absent from every candidate.
2. Extend nested grid support toward continuous streams across multiple frames. Keep explicit reading order and source provenance. Test nested layouts in both orientations.
3. Check script-specific metrics, word boundaries, font weight, formula leakage and vertical marginalia. Keep independent text-layer audits separate from reconstruction inputs and retain original scores.
4. Evaluate on unseen books with targets excluded from calibration. Preserve failed attempts and report exactly which datasets ran on each revision.
