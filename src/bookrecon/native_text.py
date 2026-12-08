"""OpenType shaping primitives for the project's native line compositor.

This module shapes one already itemized font/script span. It does not select a
fallback font, break lines, justify text, insert CJK glue, or position a page.
All public geometry is PDF bp in HarfBuzz's baseline-relative, y-up system.
Clusters index Python Unicode codepoints, never UTF-8 byte offsets.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import uharfbuzz as hb

from .fonts import file_sha256, validate_font
from .models import FontSpec

Bounds = tuple[float, float, float, float]


class NativeTextError(ValueError):
    """A shaping request cannot preserve the supplied visible content."""


@dataclass(frozen=True)
class ShapedGlyph:
    glyph_id: int
    cluster: int
    unicode: str
    x_advance: float
    y_advance: float
    x_offset: float
    y_offset: float
    ink_bounds: Bounds | None
    cluster_end: int
    font_units: tuple[int, int, int, int]
    ink_bounds_units: Bounds | None


@dataclass(frozen=True)
class ShapedSpan:
    text: str
    font_id: str
    font_sha256: str
    face_index: int
    size: float
    upem: int
    glyphs: tuple[ShapedGlyph, ...]
    x_advance: float
    y_advance: float
    ink_bounds: Bounds | None
    ascender: float
    descender: float
    line_gap: float
    script: str
    language: str
    direction: str
    features: tuple[tuple[str, int], ...]
    shaping_engine: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _FontData:
    data: bytes
    sha256: str
    upem: int
    font: Any


@lru_cache(maxsize=32)
def _font_data(
    path: str, mtime_ns: int, byte_size: int, face_index: int, expected_hash: str
) -> _FontData:
    del mtime_ns, byte_size  # Cache invalidation includes the physical file stat.
    spec = FontSpec(
        id="native-shaping-font", path=path, sha256=expected_hash, face_index=face_index
    )
    validate_font(spec)
    data = Path(path).read_bytes()
    face = hb.Face(data, face_index)
    font = hb.Font(face)
    hb.ot_font_set_funcs(font)
    upem = face.upem
    if upem <= 0:
        raise NativeTextError("Font has no valid units-per-em")
    font.scale = (upem, upem)
    return _FontData(data, file_sha256(path), upem, font)


def _bounds(extents) -> Bounds | None:
    if extents is None or not extents.width or not extents.height:
        return None
    x0, x1 = extents.x_bearing, extents.x_bearing + extents.width
    y0, y1 = extents.y_bearing, extents.y_bearing + extents.height
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def shape_text(
    text: str,
    font: FontSpec,
    size: float,
    *,
    features: dict[str, int | bool] | None = None,
    script: str | None = None,
    language: str = "zh-CN",
    direction: str = "ltr",
) -> ShapedSpan:
    """Shape an explicit physical font without changing content or glyph outlines.

    A one-glyph ligature carries its complete source cluster in ``unicode``.
    For a cluster producing several glyphs, only its first emitted glyph carries
    the source text; followers have ``unicode=''``. The initial native PDF writer
    rejects such clusters explicitly instead of inventing duplicate/empty text.
    The line compositor may still inspect their real shaping measurements.
    """
    if not isinstance(text, str):
        raise NativeTextError("Text must be Unicode")
    if not math.isfinite(size) or size <= 0:
        raise NativeTextError("Font size must be a positive finite PDF bp value")
    if direction not in {"ltr", "rtl", "ttb", "btt"}:
        raise NativeTextError("Unsupported shaping direction")
    if any(unicodedata.category(char) == "Cc" or 0xD800 <= ord(char) <= 0xDFFF for char in text):
        raise NativeTextError("A shaping span must not contain controls, line breaks or surrogates")
    path = Path(font.path).expanduser().resolve()
    stat = path.stat()
    resource = _font_data(str(path), stat.st_mtime_ns, stat.st_size, font.face_index, font.sha256)
    buffer = hb.Buffer()
    buffer.add_codepoints([ord(char) for char in text])
    buffer.cluster_level = hb.BufferClusterLevel.MONOTONE_GRAPHEMES
    buffer.guess_segment_properties()
    buffer.direction = direction
    if script:
        buffer.script = script
    buffer.language = language
    feature_values = {str(key): int(value) for key, value in (features or {}).items()}
    hb.shape(resource.font, buffer, feature_values)
    infos, positions = buffer.glyph_infos, buffer.glyph_positions or []
    starts = sorted({info.cluster for info in infos})
    endings = dict(zip(starts, [*starts[1:], len(text)]))
    if any(not 0 <= value < len(text) for value in starts):
        raise NativeTextError("HarfBuzz returned a cluster outside the source Unicode span")
    scale = size / resource.upem
    glyphs, seen = [], set()
    pen_x = pen_y = 0.0
    aggregate = None
    for info, position in zip(infos, positions):
        if info.codepoint == 0:
            original = text[info.cluster : endings[info.cluster]]
            raise NativeTextError(
                f"Font {font.id!r} has a .notdef shaped glyph for source cluster {original!r}"
            )
        units = _bounds(resource.font.get_glyph_extents(info.codepoint))
        bounds = tuple(value * scale for value in units) if units else None
        source = text[info.cluster : endings[info.cluster]] if info.cluster not in seen else ""
        seen.add(info.cluster)
        glyph = ShapedGlyph(
            glyph_id=info.codepoint,
            cluster=info.cluster,
            unicode=source,
            x_advance=position.x_advance * scale,
            y_advance=position.y_advance * scale,
            x_offset=position.x_offset * scale,
            y_offset=position.y_offset * scale,
            ink_bounds=bounds,
            cluster_end=endings[info.cluster],
            font_units=(
                position.x_advance,
                position.y_advance,
                position.x_offset,
                position.y_offset,
            ),
            ink_bounds_units=units,
        )
        glyphs.append(glyph)
        if bounds:
            translated = (
                pen_x + glyph.x_offset + bounds[0],
                pen_y + glyph.y_offset + bounds[1],
                pen_x + glyph.x_offset + bounds[2],
                pen_y + glyph.y_offset + bounds[3],
            )
            aggregate = (
                translated
                if aggregate is None
                else (
                    min(aggregate[0], translated[0]),
                    min(aggregate[1], translated[1]),
                    max(aggregate[2], translated[2]),
                    max(aggregate[3], translated[3]),
                )
            )
        pen_x += glyph.x_advance
        pen_y += glyph.y_advance
    extents = resource.font.get_font_extents(direction)
    return ShapedSpan(
        text=text,
        font_id=font.id,
        font_sha256=resource.sha256,
        face_index=font.face_index,
        size=size,
        upem=resource.upem,
        glyphs=tuple(glyphs),
        x_advance=pen_x,
        y_advance=pen_y,
        ink_bounds=aggregate,
        ascender=(extents.ascender * scale if extents else 0),
        descender=(extents.descender * scale if extents else 0),
        line_gap=(extents.line_gap * scale if extents else 0),
        script=str(buffer.script),
        language=str(buffer.language),
        direction=str(buffer.direction),
        features=tuple(sorted(feature_values.items())),
        shaping_engine=f"uharfbuzz-{hb.__version__}/HarfBuzz-{hb.version_string()}",
    )
