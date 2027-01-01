"""Measure type specimens only. No page reconstruction or semantic assignments."""

import sys
from collections import Counter
from io import BytesIO
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import pdfplumber
import pypdfium2 as pdfium
import typst
from PIL import Image

from bookrecon.glyphs.font_catalog import typst_family_name
from bookrecon.solver.imprint import face_distance, trimmed
from bookrecon.typst_engine.literals import encode_typst_string_literal as quote

from ..a92.scan import read, write
from .type_evidence import available_faces, resolve


def specimens(samples, family, weight, pt, dest, *, italic=False, project=False, tracking=None):
    """Batch natural-advance probes, preserving the actual embedded face names."""
    settings = f"""#set page(width:auto,height:auto,margin:3pt)
#set text(font:{quote(family)},weight:{weight},style:{'"italic"' if italic else '"normal"'},size:{pt}pt,lang:"zh")
"""
    if tracking is not None:
        settings += f"#set text(tracking:{tracking}pt)\n"
    code = settings + "\n#pagebreak()\n".join(f"#box(text({quote(text)}))" for text in samples)
    blob, warnings = typst.compile_with_warnings(
        code.encode(), font_paths=["fonts"], ignore_system_fonts=project
    )
    if any("unknown font" in str(w) for w in warnings):
        raise ValueError("unknown font")
    dest.write_bytes(blob)
    with pdfium.PdfDocument(blob) as doc, pdfplumber.open(BytesIO(blob)) as pdf:
        if len(doc) != len(samples):
            raise ValueError("specimen page mismatch")
        for page, layout in zip(doc, pdf.pages, strict=True):
            image = np.array(page.render(scale=4).to_pil().convert("L"))
            names = sorted({c["fontname"].split("+")[-1] for c in layout.chars})
            yield image, layout.width - 6, names


def measure(d, out, *, library=None):
    out.mkdir(parents=True)
    data, theme, votes = (
        read(d / name) for name in ["ocr.json", "theme.json", "type-evidence.json"]
    )
    scan = cv2.imread(str(d / "scan.png"), 0)
    scale = scan.shape[1] / data["size"][0]
    pt = theme["pt"]
    selected = {}
    for i, (x, y, r, b, text, confidence) in enumerate(data["rows"], 1):
        if not (
            confidence >= 0.9
            and 6 <= len(text) <= 90
            and r - x > 5 * pt
            and 0.6 * pt < b - y < 1.6 * pt
        ):
            continue
        crop = scan[round(y * scale) : round(b * scale), round(x * scale) : round(r * scale)]
        try:
            pixels, _ = trimmed(crop)
        except ValueError:
            continue
        selected[i] = (text, crop, pixels)
    if not selected:
        write(out / "faces.json", [])
        return []
    candidates = {typst_family_name(theme["font"])}
    for script, _ in Counter(v["script_class"] for v in votes.values()).most_common(3):
        option = resolve(script, "regular")
        if option:
            candidates.add(option[0])
    report = []
    italics = {
        (f.family.casefold(), f.weight)
        for f in typst.Fonts(font_paths=["fonts"]).fonts()
        if f.style == "italic"
    }
    for family in sorted(candidates if library is None else library):
        variants = [(w, False) for w in sorted(available_faces().get(family.casefold(), ()))]
        variants.extend((w, True) for name, w in sorted(italics) if name == family.casefold())
        if library is not None:
            variants = sorted(library[family])
        for weight, italic in variants:
            if library is None and weight > 700:
                continue
            samples = selected
            if library is not None:
                accepted = library[family][weight, italic]
                samples = {i: item for i, item in selected.items() if i in accepted}
                if not samples:
                    continue
            dest = out / f"sample-{len(report):02}.pdf"
            probes = specimens(
                [s[0] for s in samples.values()],
                family,
                weight,
                pt,
                dest,
                italic=italic,
                project=library is not None,
            )
            results = {}
            examples = []
            for (i, (text, crop, pixels)), (image, advance, names) in zip(
                samples.items(), probes, strict=True
            ):
                try:
                    rendered, _ = trimmed(image)
                    value = face_distance(crop, image)
                    if library is not None:
                        from bookrecon.measure.type_shape import strip_shape

                        value["whole_shape"] = value["shape"]
                        value.update(strip_shape(crop, image))
                except ValueError:
                    continue
                # Recover a logical size from ink height, separately from
                # the equivalent zero-tracking size implied by ink width.
                size = pt * (pixels.shape[0] / scale) / (rendered.shape[0] / 4)
                equivalent = pt * (pixels.shape[1] / scale) / (rendered.shape[1] / 4)
                value.update(
                    embedded=names,
                    natural_advance=advance,
                    pt_from_ink=size,
                    pt_from_width=equivalent,
                    tracking_estimate=(equivalent - size) * advance / pt / (len(text) - 1),
                )
                results[i] = value
                if len(examples) < 3:
                    examples.extend(
                        [
                            crop,
                            cv2.resize(
                                image,
                                None,
                                fx=scale / 4,
                                fy=scale / 4,
                                interpolation=cv2.INTER_AREA,
                            ),
                        ]
                    )
            if examples:
                sheet = Image.new(
                    "L", (max(x.shape[1] for x in examples), sum(len(x) + 4 for x in examples)), 255
                )
                pos = 0
                for item in examples:
                    sheet.paste(Image.fromarray(item), (0, pos))
                    pos += len(item) + 4
                sheet.save(dest.with_suffix(".png"))
            report.append(
                {
                    "family": family,
                    "weight": weight,
                    "italic": italic,
                    "pdf": dest.name,
                    "rows": results,
                }
            )
    write(out / "faces.json", report)
    return report


def candidates(report, ids):
    """Pool only the requested role. Expose competing weights even on a close tie."""
    choices = []
    for face in report:
        # Italic is evidence for inline treatment, never a whole-book default.
        if face.get("italic"):
            continue
        rows = [row for i, row in face["rows"].items() if int(i) in ids]
        if len(rows) < 2:
            continue
        stats = {
            key: median(r[key] for r in rows)
            for key in (
                "shape",
                "pt_from_ink",
                "pt_from_width",
                "tracking_estimate",
                "density_delta",
                "blur",
            )
        }
        choices.append(dict(family=face["family"], weight=face["weight"], n=len(rows), **stats))
    return sorted(choices, key=lambda c: c["shape"])


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    out.mkdir(parents=True)
    for i in range(len(read(root / "split.json"))):
        report = measure(root / str(i), out / str(i))
        ranks = candidates(report, {int(k) for f in report for k in f["rows"]})
        write(out / str(i) / "ranking.json", ranks)
        print(i, len(ranks), ranks[:1], flush=True)
