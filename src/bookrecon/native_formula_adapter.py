"""Optional XeLaTeX adapter producing exactly one local, measured formula box.

Only a restricted formula and a physical math font enter TeX. Native page/text/
graphic/image layout does not pass through it. The PDF is embedded as a vector
Form XObject and retains the canonical expression for separate semantic review.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from .fonts import file_sha256, validate_font
from .math_validate import validate_math
from .util import executable, stable_hash, write_json


def compile_local_formula(source, font, size_bp, output, optical_style="display"):
    source = validate_math(source)
    validate_font(font)
    if not 2 <= size_bp <= 150:
        raise ValueError("Local formula size outside supported range")
    key = stable_hash(
        {
            "source": source,
            "font": font.model_dump(),
            "actual_font_sha256": file_sha256(font.path),
            "size": size_bp,
            "optical_style": optical_style,
            "adapter_version": 2,
        }
    )[:20]
    output = Path(output) / key
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "formula.json"
    if metrics_path.exists() and (output / "formula.pdf").exists():
        import json

        return json.loads(metrics_path.read_text())
    suffix = Path(font.path).suffix
    font_path = output / f"math{suffix}"
    shutil.copyfile(font.path, font_path)
    mode = r"\displaystyle" if optical_style == "display" else r"\textstyle"
    # XeTeX page primitives ship the measured box directly: there is no document
    # paragraph, page template, float, or global page composition in this adapter.
    tex = "\n".join(
        [
            r"\documentclass{article}",
            r"\usepackage{amsmath,amssymb,fontspec,unicode-math}",
            rf"\setmathfont[Path=./,FontIndex={font.face_index}]{{math{suffix}}}",
            r"\pagestyle{empty}",
            r"\begin{document}",
            rf"\fontsize{{{size_bp:.8f}bp}}{{{size_bp * 1.2:.8f}bp}}\selectfont",
            rf"\setbox0=\hbox{{${mode} {source}$}}",
            r"\newwrite\metrics",
            r"\immediate\openout\metrics=formula.metrics",
            r"\immediate\write\metrics{\the\wd0,\the\ht0,\the\dp0}",
            r"\immediate\closeout\metrics",
            r"\pdfpagewidth=\wd0",
            r"\pdfpageheight=\dimexpr\ht0+\dp0\relax",
            r"\hoffset=-1in",
            r"\voffset=-1in",
            r"\shipout\box0",
            r"\end{document}",
        ]
    )
    (output / "formula.tex").write_text(tex, encoding="utf-8")
    result = subprocess.run(
        [
            executable("xelatex"),
            "-no-shell-escape",
            "-halt-on-error",
            "-interaction=nonstopmode",
            "formula.tex",
        ],
        check=False,
        cwd=output,
        capture_output=True,
        text=True,
        timeout=60,
    )
    (output / "compile.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Local formula compilation failed; inspect {output}/compile.log")
    dimensions = re.findall(r"([-+]?\d+(?:\.\d+)?)pt", (output / "formula.metrics").read_text())
    if len(dimensions) != 3:
        raise RuntimeError("Local formula adapter returned invalid box metrics")
    width, ascent, descent = [float(value) * 72 / 72.27 for value in dimensions]
    metrics = {
        "path": str((output / "formula.pdf").resolve()),
        "width": width,
        "ascent": ascent,
        "descent": descent,
        "canonical_latex": source,
        "font_id": font.id,
        "optical_style": optical_style,
        "adapter": "xelatex-local-formula",
        "semantic_copy_status": "separate_review",
    }
    write_json(metrics_path, metrics)
    return metrics
