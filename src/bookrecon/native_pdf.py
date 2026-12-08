"""Native PDF display-list writer: positioned font glyphs, paths and local assets.

Page composition belongs to our layout layer. This writer embeds actual font
programs and emits visible PDF text objects at the supplied glyph origins. It
does not invoke TeX, reflow text, reshape strings, or replace text with outlines.

Coordinates are top-left PDF bp. Item transforms use PDF's six affine values
in that coordinate system. Paths/strokes are drawn locally under the complete
CTM, preserving nonuniform transform effects instead of averaging their scale.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from fontTools import subset
from fontTools.cffLib import CharStrings, FDArrayIndex, FDSelect, FontDict
from fontTools.ttLib import TTFont
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    FloatObject,
    NameObject,
    NumberObject,
    TextStringObject,
)

from .fonts import file_sha256, validate_font
from .models import FontSpec


class NativePDFError(ValueError):
    """The display list cannot be emitted without losing geometry or text."""


def _mapping(value) -> dict:
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "model_dump"):
        return value.model_dump()
    raise NativePDFError("Display-list objects must be mappings or typed records")


def _number(value) -> str:
    value = float(value)
    if not math.isfinite(value):
        raise NativePDFError("PDF coordinates must be finite")
    return f"{value:.8f}".rstrip("0").rstrip(".") or "0"


def _array(values) -> ArrayObject:
    return ArrayObject([FloatObject(float(value)) for value in values])


def _stream(writer, data: bytes, entries: dict | None = None):
    stream = DecodedStreamObject()
    stream.set_data(data)
    if entries:
        stream.update(entries)
    return writer._add_object(stream.flate_encode())


def _color(value) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"#?[0-9a-fA-F]{6}", value):
        raise NativePDFError("Colors must be six-digit RGB hex strings")
    value = value.lstrip("#")
    return " ".join(_number(int(value[i : i + 2], 16) / 255) for i in (0, 2, 4))


def _utf16(text: str) -> str:
    try:
        return text.encode("utf-16-be").hex().upper()
    except UnicodeEncodeError as exc:
        raise NativePDFError("Source text contains an invalid Unicode scalar") from exc


def _cmap(entries: list[str], name: str, kind: str, ros=("Adobe", "Identity", 0)) -> bytes:
    registry, ordering, supplement = ros
    if not all(re.fullmatch(r"[A-Za-z0-9_.-]+", str(value)) for value in (registry, ordering)):
        raise NativePDFError("Unsupported source font CID registry/ordering")
    lines = [
        "/CIDInit /ProcSet findresource begin",
        "12 dict begin",
        "begincmap",
        f"/CIDSystemInfo << /Registry ({registry}) /Ordering ({ordering}) /Supplement {supplement} >> def",
        f"/CMapName /{name} def",
        f"/CMapType {2 if kind == 'bfchar' else 1} def",
        "1 begincodespacerange",
        "<0000> <FFFF>",
        "endcodespacerange",
    ]
    for start in range(0, len(entries), 100):
        block = entries[start : start + 100]
        lines += [f"{len(block)} begin{kind}", *block, f"end{kind}"]
    lines += ["endcmap", "CMapName currentdict /CMap defineresource pop", "end", "end", ""]
    return "\n".join(lines).encode("ascii")


def _widths(values: dict[int, float]) -> ArrayObject:
    output = ArrayObject()
    starts = sorted(values)
    index = 0
    while index < len(starts):
        first = starts[index]
        block = [FloatObject(values[first])]
        index += 1
        while index < len(starts) and starts[index] == first + len(block):
            block.append(FloatObject(values[starts[index]]))
            index += 1
        output.extend([NumberObject(first), ArrayObject(block)])
    return output


def _semantic_cff(font: TTFont, base_name: str, names: list[str]) -> None:
    """Give each semantic code a CID while preserving original CFF outlines.

    Aliases may share an unchanged charstring under distinct CIDs. Identity-H
    avoids extractor-specific custom encoding CMap failures. Curves, hints,
    private dictionaries and subroutines are retained without approximation.
    """
    cff = font["CFF "].cff
    top = cff.topDictIndex[0]
    cff.fontNames = [base_name]
    if hasattr(top, "ROS"):
        fd_array = top.FDArray
        selected = [top.CharStrings.getItemAndSelector(name) for name in [".notdef", *names]]
    else:
        private = top.Private
        fd_array = FDArrayIndex()
        fd_array.strings = cff.strings
        fd_array.GlobalSubrs = cff.GlobalSubrs
        fd = FontDict(strings=cff.strings, GlobalSubrs=cff.GlobalSubrs)
        fd.Private, fd.FontName = private, base_name
        fd_array.append(fd)
        selected = [(top.CharStrings[name], 0) for name in [".notdef", *names]]
    fd_select = FDSelect(format=3)
    fd_select.gidArray = [selector or 0 for _, selector in selected]
    new_names = [".notdef", *(f"cid{index:05d}" for index in range(1, len(selected)))]
    strings = CharStrings(None, new_names, cff.GlobalSubrs, None, fd_select, fd_array)
    for name, (charstring, selector) in zip(new_names, selected):
        charstring.fdSelectIndex = selector or 0
        strings.charStrings[name] = charstring
    top.ROS, top.CIDCount = ("Adobe", "Identity", 0), len(selected)
    top.FDArray, top.FDSelect = fd_array, fd_select
    top.charset, top.CharStrings = new_names, strings
    for key in ("Private", "Encoding"):
        top.__dict__.pop(key, None)
        top.rawDict.pop(key, None)


def _embed_font(writer, spec: FontSpec, semantics: list[tuple[int, str]]):
    validate_font(spec)
    path = Path(spec.path).expanduser().resolve()
    with path.open("rb") as stream:
        collection = stream.read(4) == b"ttcf"
    font = TTFont(
        path,
        fontNumber=spec.face_index if collection else -1,
        recalcBBoxes=True,
        recalcTimestamp=False,
    )
    try:
        if "CFF2" in font or "fvar" in font:
            raise NativePDFError("Native PDF requires an explicitly instantiated static font")
        order = font.getGlyphOrder()
        if any(not 0 < gid < len(order) for gid, _ in semantics):
            raise NativePDFError(
                f"{spec.id}: glyph ID is missing or outside the actual source font"
            )
        if len(semantics) > 65535:
            raise NativePDFError("A PDF font resource exceeds its two-byte semantic code space")
        upem = font["head"].unitsPerEm
        glyph_names = {gid: order[gid] for gid, _ in semantics}
        advances = {gid: font["hmtx"][name][0] * 1000 / upem for gid, name in glyph_names.items()}
        signature = hashlib.sha256(
            (file_sha256(path) + str(spec.face_index) + repr(semantics)).encode()
        ).digest()
        tag = "".join(chr(65 + value % 26) for value in signature[:6])
        postscript = font["name"].getDebugName(6) or "NativeFont"
        postscript = re.sub(r"[^A-Za-z0-9_.+-]", "", postscript) or "NativeFont"
        base_name = tag + "+" + postscript
        descriptor = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/FontDescriptor"),
                NameObject("/FontName"): NameObject("/" + base_name),
                NameObject("/Flags"): NumberObject(4),
                NameObject("/FontBBox"): _array(
                    [
                        getattr(font["head"], key) * 1000 / upem
                        for key in ("xMin", "yMin", "xMax", "yMax")
                    ]
                ),
                NameObject("/ItalicAngle"): FloatObject(
                    getattr(font.get("post"), "italicAngle", 0)
                ),
                NameObject("/Ascent"): FloatObject(font["hhea"].ascent * 1000 / upem),
                NameObject("/Descent"): FloatObject(font["hhea"].descent * 1000 / upem),
                NameObject("/CapHeight"): FloatObject(
                    getattr(font.get("OS/2"), "sCapHeight", font["hhea"].ascent) * 1000 / upem
                ),
                NameObject("/StemV"): NumberObject(80),
            }
        )
        options = subset.Options()
        options.layout_features = []
        options.layout_closure = False
        options.glyph_names = True
        options.recalc_timestamp = False
        options.notdef_outline = True
        subsetter = subset.Subsetter(options=options)
        subsetter.populate(glyphs=list(glyph_names.values()))
        subsetter.subset(font)
        codes = {semantic: index + 1 for index, semantic in enumerate(semantics)}
        unicode_entries = [f"<{code:04X}> <{_utf16(text)}>" for (gid, text), code in codes.items()]
        to_unicode = _stream(
            writer, _cmap(unicode_entries, "NativeUnicode", "bfchar", ("Adobe", "UCS", 0))
        )
        descendant = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/BaseFont"): NameObject("/" + base_name),
                NameObject("/DW"): NumberObject(1000),
            }
        )
        if "CFF " in font:
            _semantic_cff(font, base_name, [glyph_names[gid] for gid, _ in semantics])
            program = font["CFF "].compile(font)
            descriptor[NameObject("/FontFile3")] = _stream(
                writer,
                program,
                {
                    NameObject("/Subtype"): NameObject("/CIDFontType0C"),
                    NameObject("/Length1"): NumberObject(len(program)),
                },
            )
            ros = ("Adobe", "Identity", 0)
            encoding = NameObject("/Identity-H")
            descendant[NameObject("/Subtype")] = NameObject("/CIDFontType0")
            widths = {code: advances[gid] for (gid, _), code in codes.items()}
        elif "glyf" in font:
            program_buffer = io.BytesIO()
            font.save(program_buffer)
            program = program_buffer.getvalue()
            descriptor[NameObject("/FontFile2")] = _stream(
                writer,
                program,
                {
                    NameObject("/Length1"): NumberObject(len(program)),
                },
            )
            ros = ("Adobe", "Identity", 0)
            encoding = NameObject("/Identity-H")
            mapping = [0] * (len(semantics) + 1)
            for (gid, _), code in codes.items():
                mapping[code] = font.getGlyphID(glyph_names[gid])
            descendant[NameObject("/CIDToGIDMap")] = _stream(
                writer, b"".join(value.to_bytes(2, "big") for value in mapping)
            )
            descendant[NameObject("/Subtype")] = NameObject("/CIDFontType2")
            widths = {code: advances[gid] for (gid, _), code in codes.items()}
        else:
            raise NativePDFError("Native PDF supports static TrueType and CFF1 OpenType outlines")
        descendant[NameObject("/CIDSystemInfo")] = DictionaryObject(
            {
                NameObject("/Registry"): TextStringObject(ros[0]),
                NameObject("/Ordering"): TextStringObject(ros[1]),
                NameObject("/Supplement"): NumberObject(ros[2]),
            }
        )
        descendant[NameObject("/W")] = _widths(widths)
        descendant[NameObject("/FontDescriptor")] = writer._add_object(descriptor)
        parent = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type0"),
                NameObject("/BaseFont"): NameObject("/" + base_name),
                NameObject("/Encoding"): encoding,
                NameObject("/DescendantFonts"): ArrayObject([writer._add_object(descendant)]),
                NameObject("/ToUnicode"): to_unicode,
            }
        )
        return writer._add_object(parent), codes
    finally:
        font.close()


def _transform(values) -> tuple[float, ...]:
    if values is None:
        return (1, 0, 0, 1, 0, 0)
    if len(values) != 6 or not all(math.isfinite(float(value)) for value in values):
        raise NativePDFError("Affine transforms must contain six finite numbers")
    result = tuple(float(value) for value in values)
    if abs(result[0] * result[3] - result[1] * result[2]) < 1e-12:
        raise NativePDFError("A singular transform would discard visible content")
    return result


def _path(commands, transform=None) -> str:
    a, b, c, d, e, f = _transform(transform)
    output = []
    current = start = None
    for raw in commands:
        command, *values = raw
        command = str(command).upper()
        expected = {"M": 2, "L": 2, "C": 6, "Q": 4, "Z": 0}
        if command not in expected or len(values) != expected[command]:
            raise NativePDFError("Paths support M/L/C/Q/Z with exact coordinate counts")
        if current is None and command != "M":
            raise NativePDFError("A path must start with an explicit move")
        if command == "Q":
            x0, y0 = current
            cx, cy, x1, y1 = (float(value) for value in values)
            values = [
                x0 + 2 * (cx - x0) / 3,
                y0 + 2 * (cy - y0) / 3,
                x1 + 2 * (cx - x1) / 3,
                y1 + 2 * (cy - y1) / 3,
                x1,
                y1,
            ]
            command = "C"
        if command == "M":
            start = (float(values[0]), float(values[1]))
        if values:
            current = (float(values[-2]), float(values[-1]))
        elif command == "Z":
            current = start
        points = []
        for index in range(0, len(values), 2):
            x, y = float(values[index]), float(values[index + 1])
            points += [_number(a * x + c * y + e), _number(b * x + d * y + f)]
        output.append(" ".join([*points, {"M": "m", "L": "l", "C": "c", "Z": "h"}[command]]))
    if not output:
        raise NativePDFError("A path must contain observed drawing commands")
    return "\n".join(output)


def _bbox(value) -> tuple[float, float, float, float]:
    if value is None or len(value) != 4:
        raise NativePDFError("An asset/clip bbox must contain four coordinates")
    x0, y0, x1, y1 = (float(v) for v in value)
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
        raise NativePDFError("An asset/clip bbox must have positive finite area")
    return x0, y0, x1, y1


def _clip(item):
    output = []
    if item.get("clip") is not None:
        x0, y0, x1, y1 = _bbox(item["clip"])
        output.append(f"{_number(x0)} {_number(y0)} {_number(x1 - x0)} {_number(y1 - y0)} re W n")
    for value in item.get("clips") or []:
        clip = _mapping(value)
        output.append(_path(clip["commands"], clip.get("transform")))
        rule = clip.get("fill_rule", "nonzero")
        if rule not in {"nonzero", "evenodd"}:
            raise NativePDFError("Unknown clipping winding rule")
        output.append("W* n" if rule == "evenodd" else "W n")
    return "\n".join(output)


def _image(writer, path):
    with Image.open(path) as source:
        if source.mode == "L":
            entries = {
                NameObject("/Type"): NameObject("/XObject"),
                NameObject("/Subtype"): NameObject("/Image"),
                NameObject("/Width"): NumberObject(source.width),
                NameObject("/Height"): NumberObject(source.height),
                NameObject("/ColorSpace"): NameObject("/DeviceGray"),
                NameObject("/BitsPerComponent"): NumberObject(8),
            }
            return _stream(writer, source.tobytes(), entries)
        image = source.convert("RGBA")
        rgb = image.convert("RGB")
        entries = {
            NameObject("/Type"): NameObject("/XObject"),
            NameObject("/Subtype"): NameObject("/Image"),
            NameObject("/Width"): NumberObject(image.width),
            NameObject("/Height"): NumberObject(image.height),
            NameObject("/ColorSpace"): NameObject("/DeviceRGB"),
            NameObject("/BitsPerComponent"): NumberObject(8),
        }
        alpha = image.getchannel("A")
        if alpha.getextrema() != (255, 255):
            entries[NameObject("/SMask")] = _stream(
                writer,
                alpha.tobytes(),
                {
                    NameObject("/Type"): NameObject("/XObject"),
                    NameObject("/Subtype"): NameObject("/Image"),
                    NameObject("/Width"): NumberObject(image.width),
                    NameObject("/Height"): NumberObject(image.height),
                    NameObject("/ColorSpace"): NameObject("/DeviceGray"),
                    NameObject("/BitsPerComponent"): NumberObject(8),
                },
            )
        return _stream(writer, rgb.tobytes(), entries)


def _pdf_form(writer, path, page_index):
    reader = PdfReader(path)
    if reader.is_encrypted and not reader.decrypt(""):
        raise NativePDFError("Local PDF asset is encrypted")
    if not 0 <= page_index < len(reader.pages):
        raise NativePDFError("Local PDF asset page index does not exist")
    page = reader.pages[page_index]
    if page.rotation:
        page.transfer_rotation_to_content()
    bounds = tuple(float(v) for v in page.mediabox)
    resources = page.get("/Resources", DictionaryObject()).get_object().clone(writer)
    entries = {
        NameObject("/Type"): NameObject("/XObject"),
        NameObject("/Subtype"): NameObject("/Form"),
        NameObject("/FormType"): NumberObject(1),
        NameObject("/BBox"): _array(bounds),
        NameObject("/Resources"): resources,
    }
    if "/Group" in page:
        entries[NameObject("/Group")] = page["/Group"].clone(writer)
    content = page.get_contents()
    # ContentStream can be false as a dictionary while its instructions exist.
    return _stream(writer, content.get_data() if content is not None else b"", entries), bounds


def emit_native_pdf(pages: Sequence[Any], fonts: Mapping[str, FontSpec], out: str | Path) -> str:
    """Emit a stable ordered display list to a PDF, returning its absolute path.

    Glyph records require ``glyph_id, unicode, x, y``. Each glyph has an explicit
    final top-left-page baseline origin; HarfBuzz offsets/advances have already
    been applied by our compositor. Unicode strings can contain a full ligature
    cluster and semantic aliases can share one physical glyph. Empty cluster
    strings are rejected until multi-glyph cluster extraction is supported.
    """
    if not pages:
        raise NativePDFError("No native pages supplied")
    normalized = []
    semantics: dict[str, list[tuple[int, str]]] = {}
    seen_semantics: dict[str, set[tuple[int, str]]] = {}
    for raw_page in pages:
        page = _mapping(raw_page)
        width, height = float(page["width"]), float(page["height"])
        if not all(math.isfinite(v) and v > 0 for v in (width, height)):
            raise NativePDFError("Native page sizes must be positive finite PDF bp")
        items = [_mapping(item) for item in page.get("items", [])]
        for item in items:
            layer = float(item.get("layer", 0))
            if not math.isfinite(layer):
                raise NativePDFError("Layer order must be finite")
            if item.get("type") == "glyphs":
                identifier = item["font_id"]
                if identifier not in fonts:
                    raise NativePDFError(f"Unknown exact font {identifier!r}")
                if not math.isfinite(float(item["size"])) or float(item["size"]) <= 0:
                    raise NativePDFError("Glyph font size must be positive and finite")
                glyphs = [_mapping(glyph) for glyph in item["glyphs"]]
                item["glyphs"] = glyphs
                values = semantics.setdefault(identifier, [])
                seen = seen_semantics.setdefault(identifier, set())
                for glyph in glyphs:
                    text = glyph.get("unicode")
                    if not isinstance(text, str) or not text:
                        raise NativePDFError(
                            "Multi-glyph/empty Unicode clusters are not safely supported; "
                            "do not duplicate or discard source text"
                        )
                    _utf16(text)
                    gid = glyph["glyph_id"]
                    if not isinstance(gid, int) or isinstance(gid, bool):
                        raise NativePDFError("Glyph IDs must be original-font integers")
                    semantic = (gid, text)
                    if semantic not in seen:
                        values.append(semantic)
                        seen.add(semantic)
                    _number(glyph["x"])
                    _number(glyph["y"])
        page["items"] = items
        normalized.append(page)
    writer = PdfWriter()
    writer.pdf_header = "%PDF-1.7"
    resources, code_maps = {}, {}
    for index, identifier in enumerate(sorted(semantics)):
        reference, codes = _embed_font(writer, fonts[identifier], semantics[identifier])
        resources[identifier] = (f"F{index + 1}", reference)
        code_maps[identifier] = codes
    asset_cache = {}
    for page_data in normalized:
        width, height = float(page_data["width"]), float(page_data["height"])
        page = writer.add_blank_page(width, height)
        font_resources, xobjects = DictionaryObject(), DictionaryObject()
        fragments = [f"q 1 0 0 -1 0 {_number(height)} cm"]
        for _, item in sorted(
            enumerate(page_data["items"]),
            key=lambda pair: (float(pair[1].get("layer", 0)), pair[0]),
        ):
            kind = item.get("type")
            matrix = _transform(item.get("transform"))
            # ClipSpec transforms already map to page/top-left space. Apply
            # them before the item's local CTM instead of transforming twice.
            fragments += ["q", _clip(item), " ".join(_number(v) for v in matrix) + " cm"]
            if kind == "glyphs":
                identifier = item["font_id"]
                name, reference = resources[identifier]
                font_resources[NameObject("/" + name)] = reference
                fill_col = _color(item.get("color", "000000"))
                sw = float(item.get("stroke_width", 0.0) or 0.0)
                fragments.append(fill_col + " rg")
                if sw > 1e-4:
                    stroke_col = _color(item.get("stroke_color", item.get("color", "000000")))
                    fragments += [stroke_col + " RG", _number(sw) + " w", "1 j"]
                fragments += [
                    "BT",
                    f"/{name} {_number(item['size'])} Tf",
                ]
                if sw > 1e-4:
                    fragments.append("2 Tr")
                for glyph in item["glyphs"]:
                    code = code_maps[identifier][(glyph["glyph_id"], glyph["unicode"])]
                    fragments += [
                        f"1 0 0 -1 {_number(glyph['x'])} {_number(glyph['y'])} Tm",
                        f"<{code:04X}> Tj",
                    ]
                if sw > 1e-4:
                    fragments.append("0 Tr")
                fragments.append("ET")
            elif kind == "path":
                stroke, fill = item.get("stroke", "000000"), item.get("fill")
                if stroke is None and fill is None:
                    raise NativePDFError("A visible path needs stroke or fill")
                if stroke is not None:
                    line_width = float(item.get("width", 0.4))
                    if not math.isfinite(line_width) or line_width <= 0:
                        raise NativePDFError("Stroke width must be positive and finite")
                    fragments += [_color(stroke) + " RG", _number(line_width) + " w"]
                    cap = item.get("line_cap", item.get("linecap", 0))
                    join = item.get("line_join", item.get("linejoin", 0))
                    cap = {"butt": 0, "round": 1, "square": 2}.get(cap, cap)
                    join = {"miter": 0, "round": 1, "bevel": 2}.get(join, join)
                    if cap not in {0, 1, 2} or join not in {0, 1, 2}:
                        raise NativePDFError("Unsupported stroke cap/join")
                    fragments += [f"{cap} J", f"{join} j"]
                    if item.get("dash"):
                        fragments.append(
                            "["
                            + " ".join(_number(v) for v in item["dash"])
                            + "] "
                            + _number(item.get("dash_offset", 0))
                            + " d"
                        )
                if fill is not None:
                    fragments.append(_color(fill) + " rg")
                fragments.append(_path(item["commands"]))
                rule = item.get("fill_rule", "nonzero")
                if rule not in {"nonzero", "evenodd"}:
                    raise NativePDFError("Unknown path winding rule")
                paint = (
                    "B"
                    if stroke is not None and fill is not None
                    else "S"
                    if stroke is not None
                    else "f"
                )
                fragments.append(paint + ("*" if rule == "evenodd" and paint != "S" else ""))
            elif kind in {"image", "math_localasset"}:
                path = Path(item["path"]).expanduser().resolve()
                x0, y0, x1, y1 = _bbox(item["bbox"])
                key = (kind, str(path), file_sha256(path), int(item.get("page_index", 0)))
                if key not in asset_cache:
                    if kind == "image":
                        asset_cache[key] = (_image(writer, path), None)
                    else:
                        asset_cache[key] = _pdf_form(writer, path, key[-1])
                reference, source_bounds = asset_cache[key]
                name = f"X{len(xobjects) + 1}"
                xobjects[NameObject("/" + name)] = reference
                if source_bounds is None:
                    values = (x1 - x0, 0, 0, -(y1 - y0), x0, y1)
                else:
                    sx0, sy0, sx1, sy1 = source_bounds
                    sx, sy = (x1 - x0) / (sx1 - sx0), (y1 - y0) / (sy1 - sy0)
                    values = (sx, 0, 0, -sy, x0 - sx * sx0, y1 + sy * sy0)
                fragments += [" ".join(_number(v) for v in values) + " cm", f"/{name} Do"]
            else:
                raise NativePDFError(f"Unknown display-list item type {kind!r}")
            fragments.append("Q")
        fragments.append("Q")
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): font_resources,
                NameObject("/XObject"): xobjects,
            }
        )
        page[NameObject("/Contents")] = _stream(writer, "\n".join(fragments).encode("ascii"))
    writer.add_metadata({"/Creator": "bookrecon native glyph compositor and PDF writer"})
    destination = Path(out).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as stream:
        writer.write(stream)
    temporary.replace(destination)
    return str(destination)
