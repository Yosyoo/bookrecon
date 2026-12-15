# AGENTS.md — BookRecon Collaborator Guide

This repository implements **BookRecon** (`v16.0`), an evidence-preserving scanned-book layout inversion and pure-vector Typst reconstruction system. Read this guide before modifying code, prompts, or models.

---

## 1. Core Architectural Principle (Read First)

BookRecon follows a **whole-book hierarchy-constrained reconstruction** pipeline (`--engine hierarchy`, default) — NOT pixel-diff local fitting and NOT per-line coordinate tracing:

1. **Stage 0 — Objective Physical & Visual Metrology (Deterministic Code + Lightweight CPU ONNX)**:
   - **Preventive curvature-gated dewarping** ([measure/dewarp.py](src/bookrecon/measure/dewarp.py)): **image preprocessing is out of core research scope** (assume well-preprocessed scans from mature tools); `dewarp.py` acts purely as a preventive safeguard — a ~3ms quadratic baseline sagitta gate bypasses flat scans untouched (0 pixel loss) and invokes official Apache-2.0 `UVDoc` CPU ONNX (`models/uvdoc/uvdoc.onnx`, ~90ms/page) only when spine curvature is severe and drops by ≥ 15% post-dewarp.
   - **Whole-book layout census** ([spec/book_census.py](src/bookrecon/spec/book_census.py)): fast strided scan across the entire PDF to infer printed odd/even parity, mirrored margins, header/footer geometry, and stratified exemplar pages.
   - **25-class layout detection & visual heading tiers** ([nontext/layout.py](src/bookrecon/nontext/layout.py), [harness/page_metrology.py](src/bookrecon/harness/page_metrology.py)): `PP-DocLayoutV3` (`rapid-layout` ONNX, ~0.28s/page CPU) runs across both target pages and whole-book exemplars to separate titles, headers, footers, folios, `footnote` vs `vision_footnote` (source notes), captions, `display_formula`, `formula_number`, `toc` (`content`), `reference`, `aside_text`, and decorative `seal`/`header_image` stamps; unsupervised cross-page heading height clustering (`cluster_book_heading_tiers`, inspired by `relevel_titles`) feeds objective visual heading tiers to Stage 1.
   - **Master header logo & running-header consensus** ([harness/master_ornament.py](src/bookrecon/harness/master_ornament.py)): pools whole-book exemplars + target pages to detect cross-page recurring `header_image` emblems (recurrence ≥ 55% + NCC ≥ 0.65), median-fuses them to suppress noise, traces 2-layer transparent pure-vector SVGs (`0` raster XObjects) bound once into `book_theme.typ`, isolates header OCR from logo glyphs and body lines, and clusters same-parity headers by edit distance.
   - **Deterministic CJK font & weight classification** ([glyphs/font_detector_onnx.py](src/bookrecon/glyphs/font_detector_onnx.py), [glyphs/font_catalog.py](src/bookrecon/glyphs/font_catalog.py)): `YuzuMarker.FontDetection` ONNX (6,150-class CJK font classifier, CPU) votes book-wide per-role scripts (`body`, `heading`, `header`, `footnote`, `source_note`, `caption`, `quote` — supplemented by whole-book exemplar `PP-DocLayoutV3` role crops) and per-line font classes; automatically upgrades single-weight Heiti heading fonts to multi-weight true-bold Heiti when bold headings are confirmed.
   - **Local mathematical formula recognition & native LaTeX rendering** ([content/formula_onnx.py](src/bookrecon/content/formula_onnx.py), [typst_engine/compiler.py](src/bookrecon/typst_engine/compiler.py)): `PP-FormulaNet_plus-M` ONNX (CPU, ~200–680ms/formula) transcribes `PP-DocLayoutV3` `display_formula` regions into high-accuracy LaTeX drafts rendered natively inside Typst 0.15 via **`@preview/mitex:0.2.6`** (`#mi(...)` / `#mitex(...)`, ~105ms cached; disable/fallback via `BOOKRECON_DISABLE_MITEX=1`).
   - **Text, line-grid & 2D table metrology** ([glyphs/atlas.py](src/bookrecon/glyphs/atlas.py), [measure/subpixel.py](src/bookrecon/measure/subpixel.py), [harness/page_metrology.py](src/bookrecon/harness/page_metrology.py)): `RapidOCR` (`PP-OCRv6 small` default; configurable via `BOOKRECON_OCR_TIER=small|hybrid|medium|tiny`), S2/S3 subpixel body size/pitch/tracking, dynamic per-font Typst line-box height probing (`measure_typst_linebox_ratio` — zero hardcoded font-height constants), per-role quote line-grid (`_measure_indent_quote_line_grid`), 2D period topology (`．` vs `。`), 2D grid-line complex table sub-inspector ([harness/table_builder.py](src/bookrecon/harness/table_builder.py)) with exact measured column-width ratios, 1-divider `open_sides` detection, pixel-measured cell glyph font sizing (`_measure_table_cell_font_pt`) + area-density guard, and pure-vector diagram reconstruction ([nontext/reconstruct.py](src/bookrecon/nontext/reconstruct.py)).

2. **Stage 1 — Global Book Hierarchy Inversion → Locked `book_theme.typ` + Open VLM Extensions** ([harness/hierarchical_vlm.py](src/bookrecon/harness/hierarchical_vlm.py)):
   - VLM inspects whole-book exemplar contact sheets, mirrored header/footer zoom strips, detail crops, and unsupervised visual heading tiers jointly to produce ONE typed `BookHierarchySpec` (plus optional Typst-verified `custom_theme_typst` helper macros for book-specific layouts), compiled deterministically into `book_theme.typ` with auto-detected `zh`/`en` text language and orthogonal layout primitives (`#hanging`, `#leader-row`, `#eq-tag`, `#two-col`, `#mi`/`#mitex`).

3. **Stage 2 & Stage 3 — Constrained Per-Page Semantic Composition, Exact Error Feedback & Relational QA** ([harness/hierarchical_vlm.py](src/bookrecon/harness/hierarchical_vlm.py), [harness/prompts.py](src/bookrecon/harness/prompts.py)):
   - VLM composes each page under `book_theme.typ` using native `mitex` LaTeX and orthogonal primitives; `enforce_page_hierarchy_constraints` blocks per-page style drift (`#set page/par/text`, negative `#v(...)`), exempts non-body `PP-DocLayoutV3` regions (`TOC`, `Reference`, `Table`, `Aside`, `FormulaNumber`) and orthogonal primitives (`#hanging`, `#leader-row`) from body `2em`/`0em` indentation forcing, and enforces symmetric blockquote gating.
   - Structural verification computes CJK recall on Chinese pages and Latin word-token recall on non-CJK/English pages; compile errors return exact 1-based relative line numbers & ±4-line snippets to the VLM, with a guaranteed-valid deterministic fallback so `book.pdf` never silently drops a page.
   - Mild 1–3 line vertical pitch drift is absorbed strictly via leading-only micro-fit (`LEAD_SCALE_STATE` in `0.97..0.88`, with `text_scale=1.0` and `fig_scale=1.0` permanently locked — never shrinking fonts or vector figures to fake `ov=0`).
   - Stage 3 uses clean `[Scan | Render]` side-by-side panels — **never** red/blue pixel-diff overlays.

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

### Graceful Offline Fallbacks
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
| `src/bookrecon/v2_pipeline.py` | End-to-end CLI/API pipeline orchestrator (`hierarchy` & legacy `facsimile`) |
| `src/bookrecon/cli.py` | Typer CLI (`bookrecon doctor`, `reconstruct`, stage subcommands) |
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
| `src/bookrecon/facsimile/` | Legacy v12 facsimile/native-PDF engine (retained for reference/tests; not default) |
| `tests/test_whole_book_v15.py` | Primary v15 regression suite (census, tables, vectors, ONNX font/formula, master logo, line-grid) |

---

## 4. Development & Verification Commands

Use the project virtualenv (`.venv`, Python 3.12, `uv`-managed):

```bash
# Check toolchain, fonts, and optional local ONNX/VL weights
.venv/bin/bookrecon doctor

# Lint (must pass with 0 errors before every commit)
.venv/bin/ruff check src/ tests/

# Run full automated test suite (currently 69 tests)
.venv/bin/pytest tests/ -q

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

- **Primary target**: Simplified Chinese horizontal single-column books (textbooks, humanities/social monographs, mixed STEM/tables/diagrams). Multi-column/vertical/non-CJK books will need explicit multi-column reading order (e.g., `PP-DocLayoutV4` once packaged for ONNX) and script-aware metrics.
- **Architectural consensus & next directions**:
  1. **Keep Typst as the single rendering backend** (do NOT introduce a second HarfBuzz/PDF backend unless a strict ancient-book/exam-sheet millimeter-alignment requirement arises); optimize micro-typography via `mitex`, font-width calibration, and paragraph-level tracking.
  2. **Fine-grained inline perception**: span-level bold/script detection (e.g., whole-paragraph bold definitions and inline bold lead-ins) and deterministic baseline wavy-underline recall.
  3. **External blind-book corpus validation**: verify generalization on unseen non-CJK, multi-column (`PP-DocLayoutV4` once ONNX-packaged), wireless-table, and photographed/curved-spine books.
