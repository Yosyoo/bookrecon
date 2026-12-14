# AGENTS.md — BookRecon Collaborator Guide

This repository implements **BookRecon** (`v15.9`), an evidence-preserving scanned-book layout inversion and pure-vector Typst reconstruction system. Read this guide before modifying code, prompts, or models.

---

## 1. Core Architectural Principle (Read First)

BookRecon follows a **whole-book hierarchy-constrained reconstruction** pipeline (`--engine hierarchy`, default) — NOT pixel-diff local fitting and NOT per-line coordinate tracing:

1. **Stage 0 — Objective Physical & Visual Metrology (Deterministic Code + Lightweight CPU ONNX)**:
   - **Whole-book layout census** ([spec/book_census.py](src/bookrecon/spec/book_census.py)): fast strided scan across the entire PDF to infer printed odd/even parity, mirrored margins, header/footer geometry, and stratified exemplar pages.
   - **25-class layout detection** ([nontext/layout.py](src/bookrecon/nontext/layout.py)): `PP-DocLayoutV3` (`rapid-layout` ONNX, ~0.28s/page CPU) separates titles, headers, footers, folios, `footnote` vs `vision_footnote` (source notes), captions, `display_formula`, `aside_text`, and decorative `seal`/`header_image` stamps.
   - **Master header logo & running-header consensus** ([harness/master_ornament.py](src/bookrecon/harness/master_ornament.py)): detects cross-page recurring `header_image` emblems (recurrence ≥ 55% + NCC ≥ 0.65), median-fuses them to suppress noise, traces 2-layer transparent pure-vector SVGs (`0` raster XObjects) bound once into `book_theme.typ`, isolates header OCR from logo glyphs, and clusters same-parity headers by edit distance.
   - **Deterministic CJK font & weight classification** ([glyphs/font_detector_onnx.py](src/bookrecon/glyphs/font_detector_onnx.py), [glyphs/font_catalog.py](src/bookrecon/glyphs/font_catalog.py)): `YuzuMarker.FontDetection` ONNX (6,150-class CJK font classifier, CPU) votes book-wide per-role scripts (`body`, `heading`, `header`, `footnote`, `source_note`, `caption`, `quote`) and per-line font classes; automatically upgrades single-weight Heiti heading fonts to multi-weight true-bold Heiti when bold headings are confirmed.
   - **Local mathematical formula recognition** ([content/formula_onnx.py](src/bookrecon/content/formula_onnx.py)): `PP-FormulaNet_plus-M` ONNX (CPU, ~200–680ms/formula) transcribes `PP-DocLayoutV3` `display_formula` regions into high-accuracy LaTeX drafts (preserving multi-line `\\` breaks) injected into Stage 2 manifests.
   - **Text & line-grid metrology** ([glyphs/atlas.py](src/bookrecon/glyphs/atlas.py), [measure/subpixel.py](src/bookrecon/measure/subpixel.py), [harness/page_metrology.py](src/bookrecon/harness/page_metrology.py)): `RapidOCR` (`PP-OCRv6 small` default; configurable via `BOOKRECON_OCR_TIER=small|hybrid|medium|tiny`), S2/S3 subpixel body size/pitch/tracking, per-role quote line-grid (`_measure_indent_quote_line_grid`), 2D period topology (`．` vs `。`), 2D grid-line complex table sub-inspector ([harness/table_builder.py](src/bookrecon/harness/table_builder.py)), and pure-vector diagram reconstruction ([nontext/reconstruct.py](src/bookrecon/nontext/reconstruct.py)).

2. **Stage 1 — Global Book Hierarchy Inversion → Locked `book_theme.typ`** ([harness/hierarchical_vlm.py](src/bookrecon/harness/hierarchical_vlm.py)):
   - VLM inspects whole-book exemplar contact sheets, mirrored header/footer zoom strips, and detail crops jointly to produce ONE typed `BookHierarchySpec`, compiled deterministically into `book_theme.typ` (optionally cached via `book_spec_cache` for zero-drift cross-chapter reuse).

3. **Stage 2 & Stage 3 — Constrained Per-Page Semantic Composition & Relational QA** ([harness/hierarchical_vlm.py](src/bookrecon/harness/hierarchical_vlm.py), [harness/prompts.py](src/bookrecon/harness/prompts.py)):
   - VLM emits ONLY calls to locked `book_theme.typ` macros; `enforce_page_hierarchy_constraints` blocks per-page style drift (`#set text/par/page`, negative `#v(...)`) and deterministically enforces measured paragraph indentation (`2em` vs `0em`) and symmetric blockquote gating (`allow_blockquote=False` strips illicit blockquotes; `require_blockquote=True` heavily penalizes dropping `#blockquote`).
   - Mild 1–3 line vertical pitch drift is absorbed via leading-only line-grid micro-fit (`LEAD_SCALE_STATE`, keeping font & figure sizes locked) rather than firing overflow alarms that induce reward hacking.
   - Stage 3 uses clean `[Scan | Render]` side-by-side panels — **never** red/blue pixel-diff overlays.

---

## 2. Hard Engineering Boundaries (Must Follow)

### Code vs. VLM Responsibility Boundary
- **Deterministic code locks ONLY cross-book physical/grammatical invariants**: trim size, mirrored margins, optical body/quote line pitch & tracking, paragraph-level `2em`/`0em` indentation, 2D period inner-hole topology, 2D table grid lines, ONNX pixel font classification, master vector logos, and valid Typst syntax.
- **Ambiguous local semantic features belong to the VLM (soft hints ONLY, never unconditional hard overrides)**: e.g., whether horizontal body rules belong to `#example-block` vs. three-line tables vs. section dividers; whether circled markers (`①②③`) are footnotes vs. inline prose lists; reading order & spatial wrap topology.

### Zero-Overfitting Rule
- **NEVER** put specific book titles, author names, chapter names, figure/table numbers, concrete test sentences, or sample-specific OCR garbles anywhere in `src/bookrecon/` (code, regexes, comments, fallback samples, or prompts).
- All active VLM prompts live in ONE centralized file: [src/bookrecon/harness/prompts.py](src/bookrecon/harness/prompts.py). Keep them concise, role-abstract, and example-free.
- Any new rule or heuristic must be grounded in universal typographic geometry or syntax and covered by a unit test using synthetic data.

### Graceful Offline Fallbacks
- All optional local ONNX weights live under gitignored `models/` and **must** degrade gracefully (`return None` / `{}` / `[]`) when missing or disabled via env vars:
  - `models/yuzumarker-font-detection/` (`font-detector.onnx` + `font-labels-ex.json`) — override/disable via `BOOKRECON_FONT_ONNX_DIR`
  - `models/pp-formulanet-plus-m/` (`pp_formulanet_plus_m.onnx` + `tokenizer.json`) — override/disable via `BOOKRECON_FORMULA_ONNX_DIR`
  - `models/PaddleOCR-VL-*/` (optional local VL, auto-discovers highest version via `default_vl_model_dir()`) — override via `BOOKRECON_VL_MODEL_DIR`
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

# Run full automated test suite (currently 60 tests)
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
- **Open architectural directions under exploration**:
  1. **Character/atom-level alignment + composite atomic blocks** (e.g., $\widehat{AB}$, wavy underlines, inline math as indivisible boxes) to measure book-wide char/line spacing with `~0.05pt` precision and optionally apply sparse Typst `#h(delta)` + fixed-height baseline `#box` or a hybrid `BookIR → HarfBuzz/PDF-TJ + Typst Form XObject` backend.
  2. **`mitex` (WASM LaTeX math in Typst)** to consume `PP-FormulaNet+` LaTeX directly with minimal syntax translation.
  3. **Curved-page dewarping (`UVDoc` ONNX)** gated by detected baseline curvature for photographed/thick-spine scans.
