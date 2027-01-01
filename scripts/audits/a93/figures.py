"""Blind visual gates on generated SVG, before and after geometric registration."""

import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pdfplumber
import pypdfium2 as pdfium
import typst

from bookrecon.nontext.detect import NonTextRegion
from bookrecon.nontext.reconstruct import reconstruct_vector_diagram
from bookrecon.nontext.svg_candidate import parse_svg, registration, translated
from bookrecon.verification.figure_fidelity import verify_revectorized_figure

from ..a92.scan import read, write
from .direction import audit_direction


def vector(root, dest, w, h):
    svg = ET.tostring(root, encoding="unicode")
    (dest / "art.svg").write_text(svg)
    src = f"""#set page(width:{w / 2.5}pt,height:{h / 2.5}pt,margin:0pt)
#image(bytes(sys.inputs.at("svg")),format:"svg",width:{w / 2.5}pt,height:{h / 2.5}pt,fit:"stretch")"""
    (dest / "art.pdf").write_bytes(
        typst.compile(src.encode(), sys_inputs={"svg": svg}, font_paths=["fonts"])
    )


def inspect(scan, dest, im):
    h, w = im.shape[:2]
    pdf = dest / "art.pdf"
    with pdfium.PdfDocument(pdf) as doc:
        if len(doc) != 1:
            raise ValueError("invalid asset pages")
        page = doc[0]
        pic = (
            page.render(scale=max(w / page.get_width(), h / page.get_height()))
            .to_pil()
            .convert("RGB")
            .resize((w, h))
        )
    rgb = cv2.cvtColor(np.array(pic), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(dest / "compare-p1.png"), np.hstack([im, rgb]))
    v = verify_revectorized_figure(scan, pdf, check_ocr=True, px_per_pt=2.5)
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    direction = audit_direction(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), gray)
    reversed_arrow = direction["consistent"] is False
    with pdfplumber.open(pdf) as doc:
        return gray, {
            "gate": v.accepted and not reversed_arrow,
            "direction": direction,
            "original_gate": v.accepted,
            "reason": "reversed connector" if reversed_arrow else v.reason,
            "iou": v.dark_iou,
            "edges": v.edge_corr,
            "ocr": v.ocr_text_recall,
            "images": len(doc.pages[0].images),
            "pdf_chars": len(doc.pages[0].chars),
            "color_mae": round(float(cv2.absdiff(im, rgb).mean()), 3),
        }


def evaluate(scan, name):
    d = scan.parent
    dest = d / name
    im = cv2.imread(str(scan))
    h, w = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if name == "contour":
        dest.mkdir(exist_ok=True)
        reconstruct_vector_diagram(
            gray,
            NonTextRegion(kind="vector_diagram", region_index=0, bbox_px=(0, 0, w, h)),
            0.4,
            dest / "art.pdf",
            cjk_font_path="fonts/SourceHanSerifCN-Medium.otf",
        )
        return inspect(scan, dest, im)[1]
    if not read(dest / "info.json")["complete"]:
        return {"error": "truncated"}
    repairs = []
    root = parse_svg((dest / "raw.txt").read_text(), repairs)
    vector(root, dest, w, h)
    before, stats = inspect(scan, dest, im)
    dx, dy = registration(gray, before)
    translated(root, dx, dy, w, h)
    refined = dest / "registered"
    refined.mkdir(exist_ok=True)
    vector(root, refined, w, h)
    _, after = inspect(scan, refined, im)
    return {
        "repairs": repairs,
        "before": stats,
        "after": after,
        "translation": [dx, dy],
        "labels": [e.text for e in root.iter("text")],
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for scan in sorted(root.glob("*/scan.png")):
        for model in sys.argv[2:]:
            output = scan.parent / (model + ".json")
            if output.exists() or (
                model != "contour" and not (scan.parent / model / "info.json").exists()
            ):
                continue
            try:
                report = evaluate(scan, model)
            except (ValueError, KeyError, ET.ParseError, typst.TypstError) as exc:
                report = {"error": str(exc)[:200]}
            print(scan.parent, model, report, flush=True)
            write(output, report)
