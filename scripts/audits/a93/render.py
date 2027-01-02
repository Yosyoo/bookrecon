"""Lower only checked relative grid primitives, never run model-provided code."""

import sys
from collections import defaultdict
from pathlib import Path

import pypdfium2 as pdfium
import typst
from PIL import Image

from bookrecon.glyphs.font_catalog import typst_family_name
from bookrecon.ir.experimental_grid import validate_plan
from bookrecon.ir.ocr_flow import join_fragments
from bookrecon.typst_engine.components import background, paired_fields, spaced_fields, style_for
from bookrecon.typst_engine.literals import encode_typst_string_literal as q

from ..a92.anchors import score, windows
from ..a92.render import norm
from ..a92.scan import read, write


def grid(node, cells):
    if isinstance(node, str):
        return "[]" if node == "_" else cells[node]
    axis, weights, children = node
    key = "columns" if axis == "x" else "rows"
    tracks = ",".join(f"{w / sum(weights) * 100:.10f}%" for w in weights)
    other = "rows" if axis == "x" else "columns"
    return (
        f"grid({other}:100%,{key}: ({tracks},)," + ",".join(grid(c, cells) for c in children) + ")"
    )


def compile_source(
    d, a, free, *, graph=None, probe=False, typography=None, mask_formulas=(), mask_streams=()
):
    if not isinstance(a, dict):
        raise TypeError("Invalid or truncated: emit compact complete JSON")
    data = read(d / "ocr.json")
    assets = read(d / "assets.json")
    t = read(d / "theme.json")
    w, h = data["size"]
    if a.get("embedded") and not d.joinpath("note.json").exists():
        raise ValueError("unexpected embedded material")
    slots = validate_plan(
        a, free, len(data["rows"]), assets, (w, h), max_leaves=120 if "note" in a else 40
    )
    pt = t["pt"]
    lead = t["pitch"] - pt
    params = f"""#set page(width:{w}pt,height:{h}pt,margin:0pt)
#set text(font:{q(typst_family_name(t["font"]))},size:{pt}pt,tracking:{t["tracking"]}pt,top-edge:0.85em,bottom-edge:-0.15em,lang:"zh")
#set par(spacing:{lead}pt,leading:{lead}pt,justify:true)
"""
    if graph:
        params += background(graph)
        if graph.formulas:
            from bookrecon.typst_engine.compiler import MITEX_PACKAGE_SPEC, mitex_available

            if not mitex_available():
                raise ValueError("MiTeX unavailable")
            params += f'#import "{MITEX_PACKAGE_SPEC}": mitex\n'
    cells = {k: f'align(center+horizon,image("{k}.png",width:{r[2]}pt))' for k, r in assets.items()}
    code = []
    for j, s in enumerate(a["streams"]):
        texts = [join_fragments([data["rows"][i - 1][4] for i in p]) for p in s["paragraphs"]]
        pars = [q(text) for text in texts]
        heading = s["role"] == "heading"
        if not free:
            body = " + parbreak() + ".join("text(" + p + ")" for p in pars)
            if heading:
                body = f"align(center,text(size:1.2em,{body}))"
            if s["role"] == "body" and a["columns"] > 1:
                body = f"columns({a['columns']},{body})"
            cells[s["name"]] = body
            continue
        chain = s["frames"]
        note = a.get("note") if s["role"] == "note" else None
        for k in chain:
            if min(slots[k]) < (note[0] if note else pt):
                raise ValueError(f"frame {k} smaller than one em")
        chunks = [
            f"opportunities({p},"
            + ("it => text(size:1.2em,it)" if heading and not graph else "it => it")
            + ")"
            for p in pars
        ]
        if graph:
            from bookrecon.typst_engine.components import rich_opportunities

            for treatment in graph.composition.treatments:
                if treatment.first == int(chain[0][1:]) and treatment.marks:
                    try:
                        chunks = rich_opportunities(texts, treatment.marks)
                    except ValueError as exc:
                        raise ValueError(f"stream first={treatment.first}, {exc}") from exc
        pieces = " + ".join((f"paragraph-start({c})" if i else c) for i, c in enumerate(chunks))
        if graph:
            first = int(chain[0][1:])
            entry = next(st for st in graph.composition.streams if st.order[0] == first)
            if entry.style == "formula":
                from bookrecon.formula_markup import raw_latex

                formula = f"mitex({q(raw_latex(graph.formulas[first]))})"
                # Measurement only. hide retains intrinsic layout and is never
                # passed by the trial writer or any model-accessible function.
                if first in mask_formulas:
                    formula = f"hide({formula})"
                pieces = f"({formula},)"
            elif entry.style == "spaced":
                try:
                    pieces = spaced_fields(s["paragraphs"], data["rows"], pt)
                except ValueError as exc:
                    raise ValueError(f"stream first={first} (spaced): {exc}") from exc
            elif entry.style == "paired":
                try:
                    pieces = paired_fields(s["paragraphs"], data["rows"], lead)
                except ValueError as exc:
                    raise ValueError(f"stream first={first} (paired): {exc}") from exc
            elif entry.style == "indented":
                indent = getattr((typography or {}).get(first), "indent", 2)
                chunks = [
                    f"(h({indent}em) + ({c}).first(),) + ({c}).slice(1)"
                    if para[0] in entry.starts
                    else c
                    for c, para in zip(chunks, s["paragraphs"], strict=True)
                ]
                pieces = " + ".join(
                    (f"paragraph-start({c})" if i else c) for i, c in enumerate(chunks)
                )
        dims = "".join(f"({q(k)},{slots[k][0]}pt,{slots[k][1]}pt)," for k in chain)
        style = "it => it"
        if note:
            size, pitch = map(float, note)
            style = f"it => {{set text(size:{size}pt,tracking:0pt); set par(leading:{pitch - size}pt,spacing:{pitch - size}pt); it}}"
        if graph:
            override = (typography or {}).get(first)
            settings = style_for(graph, first, explicit_weight=override is not None)
            style = f"it => {{let base = {style}; let it = base(it); {settings}}}"
            if override is not None:
                style = override.wrap(style)
            if first in mask_streams:
                style = f"it => {{let base = {style}; hide(base(it))}}"
        code.append(
            f"let st{j} = {style}\nlet p{j} = {pieces}\nlet (v{j},n{j}) = thread(p{j},({dims}),partial:true,style:st{j})\nif n{j} < p{j}.len() {{ spill.push(st{j}(p{j}.slice(n{j}).join([]))) }}"
        )
        if probe:
            code.append(f"metadata(({q(chain[0])},p{j}.len()-n{j}))")
        for k in chain:
            cells[k] = f"v{j}.at({q(k)})"
    if not free:
        return params + "\n\n".join("#(" + cells[k] + ")" for k in a["sequence"])
    impl = Path("src/bookrecon/typst_engine/thread.typ").read_text()
    return (
        params
        + impl
        + "\n#context {\nlet spill = ()\n"
        + "\n".join(code)
        + f"""\nblock(width:100%,height:100%,breakable:false,{grid(a["tree"], cells)})
if spill.len()>0 {{pagebreak(); spill.join(parbreak())}}
}}"""
    )


def references(data):
    index = defaultdict(list)
    for x, y, u, v, t, _ in data["rows"]:
        s = norm(t)
        windows(
            [(c, 0, x + (i + 0.5) * (u - x) / len(s), (y + v) / 2) for i, c in enumerate(s)], index
        )
    return {k: v[0] for k, v in index.items() if len(v) == 1}


def trial(folder, *, graph=None, typography=None):
    d = folder.parent
    plan = read(folder / "proposal.json")
    if (
        isinstance(plan, dict)
        and not folder.name.startswith(("F", "G", "H"))
        and ("note" in plan or plan.get("embedded"))
    ):
        raise ValueError("untrusted typography or asset claims")
    src = compile_source(d, plan, folder.name[0] in "BDFGH", graph=graph, typography=typography)
    (folder / "trial.typ").write_text(src)
    blob, warnings = typst.compile_with_warnings(
        src.encode(), root=str(d.resolve()), font_paths=["fonts"]
    )
    write(folder / "warnings.json", [str(w) for w in warnings])
    if any("unknown font family" in str(w) for w in warnings):
        raise ValueError("unresolved font family")
    dest = folder / "trial.pdf"
    dest.write_bytes(blob)
    with pdfium.PdfDocument(blob) as doc, Image.open(d / "scan.png") as scan:
        pages = len(doc)
        for j, p in enumerate(doc):
            pic = p.render(scale=1.5).to_pil()
            pic.save(folder / f"render-{j:03}.png")
            canvas = Image.new("RGB", (2 * pic.width + 3, pic.height), "#b0b9c2")
            if j == 0:
                canvas.paste(scan.resize(pic.size))
            canvas.paste(pic, (pic.width + 3, 0))
            canvas.save(folder / f"compare-p{j + 1}.png")
    return {
        "pages": pages,
        "embedded": plan.get("embedded", {}),
        **score(references(read(d / "ocr.json")), dest),
    }


if __name__ == "__main__":
    for path in sorted(Path(sys.argv[1]).glob("*/[ABCD]*/proposal.json")):
        out = path.parent / "report.json"
        if out.exists():
            continue
        try:
            report = trial(path.parent)
        except (ValueError, KeyError, IndexError, TypeError, typst.TypstError) as e:
            report = {"error": str(e)[:350]}
        write(out, report)
        print(path.parent, report)
