"""PDF Form XObject verification for embedded single-page vector figure assets."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pdfplumber
from PIL import Image
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.generic import ContentStream

FigureVerificationStatus = Literal[
    "verified",
    "missing",
    "missing_asset",
    "off_page",
    "zero_area",
    "unsafe_path",
    "unverified",
]

_MISSING_STATUSES = frozenset(
    {"missing", "missing_asset", "off_page", "zero_area", "unsafe_path"}
)
_IDENTITY: tuple[float, float, float, float, float, float] = (
    1.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
)
_EPS = 1e-3
_MIN_VISIBLE_EXTENT_BP = 1.0
_MIN_VISIBLE_AREA_RATIO = 0.5


class FigureAssetCheck(BaseModel):
    """Per-asset PDF Form XObject verification result (never stores raw content streams)."""

    asset_id: str
    status: FigureVerificationStatus
    bbox_bp: tuple[float, float, float, float] | None = None
    output_page: int | None = None
    reason: str | None = None


class FigureVerificationSummary(BaseModel):
    """Aggregated vector-figure verification metrics for one source page."""

    checks: list[FigureAssetCheck] = Field(default_factory=list)
    missing_figures: list[str] = Field(default_factory=list)
    unverified_figures: list[str] = Field(default_factory=list)
    figure_recall: float = 1.0


@dataclass(frozen=True)
class _FormInvocation:
    sha256: str
    bbox_bp: tuple[float, float, float, float] | None
    raw_area: float
    in_page_area: float
    output_page: int
    geom_valid: bool
    reason: str | None = None


def _deref(obj: Any) -> Any:
    return obj.get_object() if hasattr(obj, "get_object") else obj


def _mul_matrix(
    m1: tuple[float, float, float, float, float, float],
    m2: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    """Multiply two PDF 2D affine matrices (row-vector convention: p' = p * m1 * m2)."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
        e1 * a2 + f1 * c2 + e2,
        e1 * b2 + f1 * d2 + f2,
    )


def _apply_matrix(
    m: tuple[float, float, float, float, float, float],
    x: float,
    y: float,
) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return (a * x + c * y + e, b * x + d * y + f)


def _parse_float_seq(obj: Any, expected_len: int) -> tuple[float, ...] | None:
    val = _deref(obj)
    if not isinstance(val, (list, tuple)) or len(val) != expected_len:
        return None
    out: list[float] = []
    for item in val:
        try:
            f = float(_deref(item))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(f):
            return None
        out.append(f)
    return tuple(out)


def _safe_asset_id(raw_ref: str) -> str:
    cleaned = str(raw_ref or "").strip().replace("\\", "/")
    p = Path(cleaned)
    if (
        not cleaned
        or cleaned.startswith("/")
        or p.is_absolute()
        or len(p.parts) != 2
        or p.parts[0] != "assets"
        or p.parts[1] in ("", ".", "..")
        or any(ch in cleaned for ch in ("\x00", "\n", "\r"))
    ):
        name = p.name if p.name not in ("", ".", "..") else "invalid"
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", name)[:64] or "invalid"
        return f"unsafe:{safe_name}"
    return f"assets/{p.parts[1]}"


def _resolve_safe_asset_path(assets_dir: Path, raw_ref: str) -> tuple[Path | None, str]:
    asset_id = _safe_asset_id(raw_ref)
    if asset_id.startswith("unsafe:"):
        return None, asset_id
    filename = asset_id.split("/", 1)[1]
    candidate = assets_dir / filename
    try:
        if candidate.is_symlink():
            return None, f"unsafe:{filename}"
        resolved_dir = assets_dir.resolve()
        resolved_cand = candidate.resolve()
        if resolved_cand.parent != resolved_dir:
            return None, f"unsafe:{filename}"
    except OSError:
        return None, f"unsafe:{filename}"
    return candidate, asset_id


def collect_expected_figures(page: dict[str, Any], assets: Path) -> list[str]:
    """Collect expected figure refs from `nontext_blocks`, keeping missing `vector_diagram` visible."""
    expected: list[str] = []
    for i, item in enumerate(page.get("nontext_blocks") or [], 1):
        kind = str(item.get("kind") or "")
        if kind == "table":
            continue
        raw_ap = str(item.get("asset_path") or "").strip()
        if kind == "vector_diagram":
            name = Path(raw_ap).name if raw_ap else ""
            if name and name not in (".", ".."):
                expected.append(f"assets/{name}")
            else:
                expected.append(f"assets/__missing_vector_diagram_F{i}.pdf")
            continue
        if not raw_ap:
            continue
        name = Path(raw_ap).name
        if name and name not in (".", "..") and (assets / name).is_file():
            expected.append(f"assets/{name}")
    return expected


def _hash_single_page_pdf_asset(
    asset_path: Path,
    cache: dict[Path, tuple[str | None, str | None]] | None = None,
) -> tuple[str | None, str | None]:
    if cache is not None and asset_path in cache:
        return cache[asset_path]
    result: tuple[str | None, str | None]
    try:
        reader = PdfReader(str(asset_path))
        if len(reader.pages) != 1:
            result = (None, "asset_not_single_page")
        else:
            contents = reader.pages[0].get_contents()
            if contents is None:
                result = (None, "asset_empty_stream")
            else:
                raw_bytes = (
                    contents.get_data()
                    if hasattr(contents, "get_data")
                    else ContentStream(contents, reader).get_data()
                )
                stripped = raw_bytes.strip()
                if not stripped:
                    result = (None, "asset_empty_stream")
                else:
                    result = (hashlib.sha256(stripped).hexdigest(), None)
    except Exception:  # noqa: BLE001
        result = (None, "asset_pdf_parse_error")
    if cache is not None:
        cache[asset_path] = result
    return result


def _form_has_nested_forms(xobj: dict[str, Any]) -> bool:
    f_res = _deref(xobj.get("/Resources"))
    f_xobjs = _deref(f_res.get("/XObject")) if isinstance(f_res, dict) else None
    if not isinstance(f_xobjs, dict):
        return False
    for raw_sub in f_xobjs.values():
        sub = _deref(raw_sub)
        if isinstance(sub, dict) and str(_deref(sub.get("/Subtype")) or "") == "/Form":
            return True
    return False


def _extract_page_form_invocations(
    reader: PdfReader,
    page_idx: int,
) -> tuple[list[_FormInvocation], str | None, bool]:
    """Inspect top-level `q`/`Q`/`cm`/`Do` on one PDF page without descending into nested Forms."""
    if page_idx < 0 or page_idx >= len(reader.pages):
        return [], "output_page_out_of_range", False

    page = reader.pages[page_idx]
    page_unverified: str | None = None
    page_geom_valid = True

    try:
        rotate = int(_deref(page.get("/Rotate")) or 0) % 360
    except (TypeError, ValueError):
        rotate = -1
    if rotate != 0:
        page_unverified = "rotated_page"
        page_geom_valid = False

    box = page.cropbox if page.get("/CropBox") is not None else page.mediabox
    try:
        llx, lly = float(box.left), float(box.bottom)
        urx, ury = float(box.right), float(box.top)
    except (AttributeError, TypeError, ValueError):
        llx = lly = urx = ury = 0.0
        page_unverified = page_unverified or "invalid_page_box"
        page_geom_valid = False

    page_w = urx - llx
    page_h = ury - lly
    if page_geom_valid and (abs(llx) > _EPS or abs(lly) > _EPS):
        page_unverified = page_unverified or "nonzero_page_origin"
        page_geom_valid = False
    if page_geom_valid and (page_w <= _EPS or page_h <= _EPS):
        page_unverified = page_unverified or "invalid_page_box"
        page_geom_valid = False

    try:
        contents = page.get_contents()
    except Exception:  # noqa: BLE001
        return [], "content_stream_parse_error", False
    if contents is None:
        return [], page_unverified, False

    try:
        cs = ContentStream(contents, reader)
        ops = cs.operations
    except Exception:  # noqa: BLE001
        return [], "content_stream_parse_error", False

    resources = _deref(page.get("/Resources"))
    xobjects = _deref(resources.get("/XObject")) if isinstance(resources, dict) else None

    ctm = _IDENTITY
    ctm_valid = True
    stack: list[tuple[tuple[float, float, float, float, float, float], bool]] = []
    invocations: list[_FormInvocation] = []
    has_nested_forms = False

    for operands, operator in ops:
        op = (
            operator
            if isinstance(operator, bytes)
            else str(operator).encode("latin1", errors="ignore")
        )
        if op == b"q":
            stack.append((ctm, ctm_valid))
        elif op == b"Q":
            if not stack:
                page_unverified = page_unverified or "unbalanced_graphics_state"
                ctm = _IDENTITY
                ctm_valid = False
            else:
                ctm, ctm_valid = stack.pop()
        elif op == b"cm":
            mat = _parse_float_seq(operands, 6)
            if mat is None:
                page_unverified = page_unverified or "malformed_cm"
                ctm_valid = False
            elif ctm_valid:
                ctm = _mul_matrix(mat, ctm)
        elif op == b"Do":
            if len(operands) != 1:
                page_unverified = page_unverified or "malformed_do"
                continue
            name = operands[0]
            raw_xobj = None
            if isinstance(xobjects, dict):
                raw_xobj = xobjects.get(name)
                if raw_xobj is None:
                    raw_xobj = xobjects.get(str(name))
            if raw_xobj is None:
                page_unverified = page_unverified or "missing_xobject_resource"
                continue
            xobj = _deref(raw_xobj)
            if not isinstance(xobj, dict):
                page_unverified = page_unverified or "invalid_xobject"
                continue
            subtype = str(_deref(xobj.get("/Subtype")) or "")
            if subtype == "/Image":
                continue
            if subtype != "/Form":
                continue

            if _form_has_nested_forms(xobj):
                has_nested_forms = True

            try:
                raw_stream = xobj.get_data()
            except Exception:  # noqa: BLE001
                page_unverified = page_unverified or "form_stream_decode_error"
                continue
            stripped = raw_stream.strip()
            if not stripped:
                continue
            digest = hashlib.sha256(stripped).hexdigest()

            form_matrix = _IDENTITY
            geom_valid = page_geom_valid and ctm_valid
            geom_reason: str | None = page_unverified if not page_geom_valid else (
                "invalid_ctm" if not ctm_valid else None
            )

            if xobj.get("/Matrix") is not None:
                parsed_m = _parse_float_seq(xobj.get("/Matrix"), 6)
                if parsed_m is None:
                    geom_valid = False
                    geom_reason = geom_reason or "malformed_form_matrix"
                else:
                    form_matrix = parsed_m

            bbox_vals = _parse_float_seq(xobj.get("/BBox"), 4)
            if bbox_vals is None:
                geom_valid = False
                geom_reason = geom_reason or "malformed_form_bbox"

            if not geom_valid or bbox_vals is None:
                invocations.append(
                    _FormInvocation(
                        sha256=digest,
                        bbox_bp=None,
                        raw_area=0.0,
                        in_page_area=0.0,
                        output_page=page_idx + 1,
                        geom_valid=False,
                        reason=geom_reason or "unverified_form_geometry",
                    )
                )
                continue

            total_m = _mul_matrix(form_matrix, ctm)
            if abs(total_m[1]) > _EPS or abs(total_m[2]) > _EPS:
                invocations.append(
                    _FormInvocation(
                        sha256=digest,
                        bbox_bp=None,
                        raw_area=0.0,
                        in_page_area=0.0,
                        output_page=page_idx + 1,
                        geom_valid=False,
                        reason="rotated_or_skewed_transform",
                    )
                )
                continue

            bx0, by0, bx1, by1 = bbox_vals
            corners = (
                _apply_matrix(total_m, bx0, by0),
                _apply_matrix(total_m, bx1, by0),
                _apply_matrix(total_m, bx1, by1),
                _apply_matrix(total_m, bx0, by1),
            )
            px0 = min(x for x, _ in corners)
            px1 = max(x for x, _ in corners)
            py0 = min(y for _, y in corners)
            py1 = max(y for _, y in corners)

            tl_x0 = px0
            tl_y0 = page_h - py1
            tl_x1 = px1
            tl_y1 = page_h - py0

            raw_w = tl_x1 - tl_x0
            raw_h = tl_y1 - tl_y0
            raw_area = raw_w * raw_h if (raw_w > _EPS and raw_h > _EPS) else 0.0

            ix0 = max(0.0, tl_x0)
            iy0 = max(0.0, tl_y0)
            ix1 = min(page_w, tl_x1)
            iy1 = min(page_h, tl_y1)
            in_w = ix1 - ix0
            in_h = iy1 - iy0
            in_page_area = in_w * in_h if (in_w > _EPS and in_h > _EPS) else 0.0
            inv_geom_valid = True
            inv_reason: str | None = None
            if in_page_area > 0.0:
                if in_w < _MIN_VISIBLE_EXTENT_BP or in_h < _MIN_VISIBLE_EXTENT_BP:
                    inv_geom_valid = False
                    inv_reason = "tiny_visible_extent"
                elif raw_area > 0.0 and in_page_area < raw_area * _MIN_VISIBLE_AREA_RATIO:
                    inv_geom_valid = False
                    inv_reason = "clipped_by_page_boundary"
            invocations.append(
                _FormInvocation(
                    sha256=digest,
                    bbox_bp=(
                        round(tl_x0, 2),
                        round(tl_y0, 2),
                        round(tl_x1, 2),
                        round(tl_y1, 2),
                    ),
                    raw_area=raw_area,
                    in_page_area=in_page_area,
                    output_page=page_idx + 1,
                    geom_valid=inv_geom_valid,
                    reason=inv_reason,
                )
            )

    if stack:
        page_unverified = page_unverified or "unbalanced_graphics_state"

    return invocations, page_unverified, has_nested_forms


def _png_invocations(pdf_path: Path, page_indices: Sequence[int] | None):
    """Index visible, losslessly embedded raster pixels once per executed occurrence."""
    images = []
    with pdfplumber.open(pdf_path) as doc:
        for idx in range(len(doc.pages)) if page_indices is None else page_indices:
            page = doc.pages[idx]
            for im in page.images:
                box = tuple(float(im[k]) for k in ("x0", "top", "x1", "bottom"))
                x, y, r, b = box
                visible = max(0, min(r, page.width) - max(x, 0)) * max(0, min(b, page.height) - max(y, 0))
                if visible <= 0 or visible < (r-x)*(b-y)*_MIN_VISIBLE_AREA_RATIO:
                    continue
                digest = hashlib.sha256(im["stream"].get_data()).digest()
                images.append((tuple(im["srcsize"]), digest, idx + 1, box))
    return images


def _verify_png(asset_id, path, images):
    if images is None:
        return FigureAssetCheck(asset_id=asset_id, status="unverified", reason="raster_decode_failed")
    try:
        with Image.open(path) as img:
            size = img.size
            mode = "L" if img.mode in ("L", "LA") else "RGB"
            digest = hashlib.sha256(img.convert(mode).tobytes()).digest()
    except (OSError, ValueError):
        return FigureAssetCheck(asset_id=asset_id, status="unverified", reason="png_decode_failed")
    for i, (dims, data, page_number, box) in enumerate(images):
        if dims == size and data == digest:
            images.pop(i)
            return FigureAssetCheck(asset_id=asset_id, status="verified", reason="raster_pixels_matched",
                                    output_page=page_number, bbox_bp=box)
    if any(dims == size for dims, *_ in images):
        return FigureAssetCheck(asset_id=asset_id, status="unverified", reason="raster_pixels_differ")
    return FigureAssetCheck(asset_id=asset_id, status="missing", reason="raster_not_executed")


def verify_pdf_vector_figures(
    pdf_path: Path,
    expected_figures: Sequence[str],
    composed_typst: str = "",
    *,
    page_indices: Sequence[int] | None = None,
    reader: PdfReader | None = None,
    asset_sha_cache: dict[Path, tuple[str | None, str | None]] | None = None,
) -> FigureVerificationSummary:
    """Verify expected figure assets against executed Form XObjects in `pdf_path`."""
    if not expected_figures:
        return FigureVerificationSummary()

    assets_dir = pdf_path.parent / "assets"
    resolved_items: list[tuple[str, str, Path | None, bool]] = []
    needs_pdf_parse = False

    for raw_ref in expected_figures:
        cand_path, asset_id = _resolve_safe_asset_path(assets_dir, raw_ref)
        is_pdf = cand_path is not None and cand_path.suffix.lower() == ".pdf"
        if is_pdf and cand_path is not None and cand_path.is_file():
            needs_pdf_parse = True
        resolved_items.append((raw_ref, asset_id, cand_path, is_pdf))

    invocations: list[_FormInvocation] = []
    any_page_unverified: str | None = None
    any_nested_forms = False

    if needs_pdf_parse:
        active_reader = reader
        if active_reader is None:
            try:
                active_reader = PdfReader(str(pdf_path))
            except Exception:  # noqa: BLE001
                active_reader = None
                any_page_unverified = "pdf_open_error"

        if active_reader is not None:
            target_indices = (
                list(page_indices)
                if page_indices is not None
                else list(range(len(active_reader.pages)))
            )
            for idx in target_indices:
                page_invs, page_unv, nested = _extract_page_form_invocations(
                    active_reader, idx
                )
                invocations.extend(page_invs)
                if page_unv and any_page_unverified is None:
                    any_page_unverified = page_unv
                if nested:
                    any_nested_forms = True

    rasters = None
    if any(path and path.suffix.lower() == ".png" for _, _, path, _ in resolved_items):
        try:
            rasters = _png_invocations(pdf_path, page_indices)
        except Exception:  # noqa: BLE001 - unsupported streams provide no proof.
            rasters = None
    used = [False] * len(invocations)
    checks: list[FigureAssetCheck] = []

    for raw_ref, asset_id, cand_path, is_pdf in resolved_items:
        if cand_path is None:
            checks.append(
                FigureAssetCheck(
                    asset_id=asset_id,
                    status="unsafe_path",
                    reason="unsafe_asset_path",
                )
            )
            continue

        if not cand_path.is_file():
            checks.append(
                FigureAssetCheck(
                    asset_id=asset_id,
                    status="missing_asset",
                    reason="asset_file_missing",
                )
            )
            continue

        if cand_path.suffix.lower() == ".png":
            checks.append(_verify_png(asset_id, cand_path, rasters))
            continue

        if not is_pdf:
            if raw_ref in composed_typst or asset_id in composed_typst:
                checks.append(
                    FigureAssetCheck(
                        asset_id=asset_id,
                        status="verified",
                        reason="non_pdf_asset_referenced",
                    )
                )
            else:
                checks.append(
                    FigureAssetCheck(
                        asset_id=asset_id,
                        status="missing",
                        reason="not_referenced_in_typst",
                    )
                )
            continue

        digest, asset_err = _hash_single_page_pdf_asset(cand_path, asset_sha_cache)
        if digest is None:
            checks.append(
                FigureAssetCheck(
                    asset_id=asset_id,
                    status="unverified",
                    reason=asset_err or "asset_unreadable",
                )
            )
            continue

        match_verified = next(
            (
                i
                for i, inv in enumerate(invocations)
                if not used[i]
                and inv.sha256 == digest
                and inv.geom_valid
                and inv.in_page_area > 0.0
            ),
            None,
        )
        if match_verified is not None:
            used[match_verified] = True
            inv = invocations[match_verified]
            checks.append(
                FigureAssetCheck(
                    asset_id=asset_id,
                    status="verified",
                    bbox_bp=inv.bbox_bp,
                    output_page=inv.output_page,
                )
            )
            continue

        match_unverified = next(
            (
                i
                for i, inv in enumerate(invocations)
                if not used[i] and inv.sha256 == digest and not inv.geom_valid
            ),
            None,
        )
        if match_unverified is not None:
            used[match_unverified] = True
            inv = invocations[match_unverified]
            checks.append(
                FigureAssetCheck(
                    asset_id=asset_id,
                    status="unverified",
                    output_page=inv.output_page,
                    reason=inv.reason or "unverified_form_geometry",
                )
            )
            continue

        match_bad_area = next(
            (
                i
                for i, inv in enumerate(invocations)
                if not used[i]
                and inv.sha256 == digest
                and inv.geom_valid
                and inv.in_page_area <= 0.0
            ),
            None,
        )
        if match_bad_area is not None:
            used[match_bad_area] = True
            inv = invocations[match_bad_area]
            status: FigureVerificationStatus = (
                "off_page" if inv.raw_area > 0.0 else "zero_area"
            )
            checks.append(
                FigureAssetCheck(
                    asset_id=asset_id,
                    status=status,
                    bbox_bp=inv.bbox_bp,
                    output_page=inv.output_page,
                    reason=status,
                )
            )
            continue

        if any_page_unverified or any_nested_forms:
            checks.append(
                FigureAssetCheck(
                    asset_id=asset_id,
                    status="unverified",
                    reason=any_page_unverified or "nested_form_xobject",
                )
            )
        else:
            checks.append(
                FigureAssetCheck(
                    asset_id=asset_id,
                    status="missing",
                    reason="form_xobject_not_executed",
                )
            )

    missing_figures = [c.asset_id for c in checks if c.status in _MISSING_STATUSES]
    unverified_figures = [c.asset_id for c in checks if c.status == "unverified"]
    total = len(checks)
    figure_recall = (
        round((total - len(missing_figures)) / total, 4) if total > 0 else 1.0
    )
    return FigureVerificationSummary(
        checks=checks,
        missing_figures=missing_figures,
        unverified_figures=unverified_figures,
        figure_recall=figure_recall,
    )
