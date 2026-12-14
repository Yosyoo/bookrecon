"""PP-DocLayoutV3 ONNX document layout detector wrapper (official PaddleOCR-VL layout engine)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel


class DocLayoutBox(BaseModel):
    """Single detected layout element from PP-DocLayoutV3 (pixel coordinates)."""

    label: str
    score: float
    bbox_px: tuple[float, float, float, float]


@lru_cache(maxsize=1)
def _get_doclayout_engine() -> Any | None:
    """Lazily initialize singleton PP-DocLayoutV3 ONNX engine; returns None if rapid-layout is absent."""
    try:
        from rapid_layout import ModelType, RapidLayout, RapidLayoutInput
    except ImportError:
        return None
    return RapidLayout(cfg=RapidLayoutInput(model_type=ModelType.PP_DOC_LAYOUTV3))


def doclayout_available() -> bool:
    """Return True if rapid-layout PP-DocLayoutV3 can be imported."""
    try:
        import rapid_layout  # noqa: F401
    except ImportError:
        return False
    return True


def run_doclayout(
    work_gray: np.ndarray,
    *,
    min_score: float = 0.45,
) -> list[DocLayoutBox]:
    """Run PP-DocLayoutV3 on a deskewed grayscale page and return sorted DocLayoutBoxes."""
    engine = _get_doclayout_engine()
    if engine is None:
        return []
    rgb = cv2.cvtColor(work_gray, cv2.COLOR_GRAY2BGR) if work_gray.ndim == 2 else work_gray
    res = engine(rgb)
    if res is None or res.boxes is None or res.class_names is None or res.scores is None:
        return []

    out: list[DocLayoutBox] = []
    for box, cls_name, score in zip(res.boxes, res.class_names, res.scores, strict=False):
        sc = float(score)
        if sc < min_score:
            continue
        x0, y0, x1, y1 = (float(v) for v in box)
        if x1 <= x0 + 2.0 or y1 <= y0 + 2.0:
            continue
        out.append(
            DocLayoutBox(
                label=str(cls_name),
                score=round(sc, 4),
                bbox_px=(round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)),
            )
        )
    out.sort(key=lambda b: (b.bbox_px[1], b.bbox_px[0]))
    return out


# Canonical semantic role mapping across all 25 PP-DocLayoutV3 visual classes
DOCLAYOUT_ROLE_MAP: dict[str, str] = {
    "doc_title": "title",
    "paragraph_title": "title",
    "header": "header",
    "footer": "footer",
    "number": "folio",
    "footnote": "footnote",
    "vision_footnote": "source_note",
    "figure_title": "caption",
    "table_title": "caption",
    "display_formula": "display_formula",
    "inline_formula": "inline_formula",
    "formula_number": "formula_number",
    "aside_text": "aside",
    "abstract": "abstract",
    "algorithm": "algorithm",
    "reference": "reference",
    "reference_content": "reference",
    "header_image": "stamp_or_seal",
    "footer_image": "stamp_or_seal",
    "seal": "stamp_or_seal",
    "image": "figure",
    "chart": "figure",
    "table": "table",
    "content": "toc",
    "text": "text",
    "vertical_text": "vertical_text",
}


def run_doclayout_bp(
    work_gray: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    *,
    min_score: float = 0.35,
) -> list[dict[str, Any]]:
    """Run PP-DocLayoutV3 and return all 25-class detections converted into page points (bp)."""
    sh, sw = work_gray.shape[:2]
    if sw < 16 or sh < 16 or pw_bp <= 1.0 or ph_bp <= 1.0:
        return []
    boxes = run_doclayout(work_gray, min_score=min_score)
    sx, sy = pw_bp / sw, ph_bp / sh
    return [
        {
            "label": b.label,
            "role": DOCLAYOUT_ROLE_MAP.get(b.label, b.label),
            "score": b.score,
            "bbox_bp": [
                round(b.bbox_px[0] * sx, 2),
                round(b.bbox_px[1] * sy, 2),
                round(b.bbox_px[2] * sx, 2),
                round(b.bbox_px[3] * sy, 2),
            ],
        }
        for b in boxes
    ]
