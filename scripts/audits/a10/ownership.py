"""Freeze clearance before edits and attribute formula overhang without changing any PDF."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import typst
from PIL import Image

from bookrecon.ir.region_graph import RegionGraph

from ..a92.scan import read, write
from ..a93.render import compile_source
from .inverse import render, slots


def clearance(ink, frames, owned):
    """Count old overhang in each protected frame before excluding their union."""
    mask = ink.copy()
    neighbors = {}
    owned_slots = {f"R{i}" for i in owned}
    for name, (x, y, r, b) in frames:
        region = np.s_[
            max(0, int(y * 1.5)) : int(b * 1.5) + 1, max(0, int(x * 1.5)) : int(r * 1.5) + 1
        ]
        if name not in owned_slots and (count := int(ink[region].sum())):
            neighbors[name] = count
        mask[region] = False
    return mask, neighbors


def freeze(before, dest, owned):
    """Pre-authorize only old formula ink on otherwise empty, unowned paper."""
    d = before.parent
    graph = RegionGraph.model_validate_json((before / "graph.json").read_bytes())
    if not owned or not owned <= graph.formulas.keys():
        raise ValueError("expected a formula-only scope")
    plan = read(before / "proposal.json")
    hidden = compile_source(d, plan, True, graph=graph, mask_formulas=owned)
    blob, warnings = typst.compile_with_warnings(
        hidden.encode(), root=str(d.resolve()), font_paths=["fonts"]
    )
    if warnings:
        raise ValueError("unverified ownership probe")
    original = (before / "trial.pdf").read_bytes()
    base = render(blob)
    visible = render(original)
    if visible.shape != base.shape:
        raise ValueError("formula measurement changed page dimensions")
    # No permission to paint beyond the frame. Permit only exact restoration
    # of paper formerly under this formula. Exclude neighboring slots too.
    mask = np.any(visible != base, axis=2) & np.all(base == 255, axis=2)
    size = read(d / "ocr.json")["size"]
    mask, neighbors = clearance(mask, slots(plan["tree"], [0, 0, *size], {}), owned)
    Image.fromarray(mask).save(dest / "old-ink.png")
    write(
        dest / "frozen-scope.json",
        {
            "source_digest": hashlib.sha256(original).hexdigest(),
            "owned": sorted(owned),
            "restorable": int(mask.sum()),
            "protected_frames": neighbors,
            "mask_digest": hashlib.sha256(mask.tobytes()).hexdigest(),
        },
    )
    return mask


def restored(before, after, details, mask):
    """Check the pre-render contract without changing the original box audit."""
    scope = read(after / "scope.json")
    frozen = read(after / "frozen-scope.json")
    original = (before / "trial.pdf").read_bytes()
    if (
        scope["other_frames_changed"]
        or frozen["owned"] != scope["owned"]
        or frozen["source_digest"] != hashlib.sha256(original).hexdigest()
        or frozen["mask_digest"] != hashlib.sha256(mask.tobytes()).hexdigest()
        or details["control_changes"]
        or details["outside_changed_pixels"] != details["old_overhang_removed"]
    ):
        return False
    old, new = render(original), render((after / "trial.pdf").read_bytes())
    cleared = mask & np.any(old != new, axis=2) & np.all(new == 255, axis=2)
    ok = int(cleared.sum()) == details["outside_changed_pixels"]
    write(
        after / "restoration.json",
        {"restored": int(cleared.sum()), "scope_valid": ok, "accepted": False},
    )
    return ok


def attribution(old, new, base, control, boxes):
    if not old.shape == new.shape == base.shape == control.shape:
        raise ValueError("page size changed")
    delta = np.any(old != new, axis=2)
    for x, y, r, b in boxes:
        delta[max(0, int(y * 1.5)) : int(b * 1.5) + 1, max(0, int(x * 1.5)) : int(r * 1.5) + 1] = (
            False
        )
    stable = np.all(base == control, axis=2)
    old_only = delta & stable & np.any(old != base, axis=2) & np.all(new == control, axis=2)
    new_only = delta & stable & np.any(new != control, axis=2) & np.all(old == base, axis=2)
    residual = delta & ~(old_only | new_only)
    return {
        "outside_changed_pixels": int(delta.sum()),
        "old_overhang_removed": int(old_only.sum()),
        "new_overhang_introduced": int(new_only.sum()),
        "other_outside": int(residual.sum()),
        "control_changes": int((~stable).sum()),
    }


def explain(before, after):
    if before.parent != after.parent:
        raise ValueError("different samples")
    d = before.parent
    scope = read(after / "scope.json")
    owned = set(scope["owned"])
    size = read(d / "ocr.json")["size"]
    original = read(before / "proposal.json")
    if original != read(after / "proposal.json"):
        raise ValueError("geometry or streams changed")
    rects = dict(slots(original["tree"], [0, 0, *size], {}))
    images = []
    controls = []
    manifests = []
    for folder in (before, after):
        graph = RegionGraph.model_validate_json((folder / "graph.json").read_bytes())
        if not owned or not owned <= graph.formulas.keys():
            raise ValueError("expected formula edit")
        source = compile_source(d, original, True, graph=graph)
        if source != (folder / "trial.typ").read_text(encoding="utf8"):
            raise ValueError("source not reproducible")
        hidden = compile_source(d, original, True, graph=graph, mask_formulas=owned)
        compiler = typst.Compiler(root=str(d.resolve()), font_paths=["fonts"])

        def measure(program, compiler=compiler):
            blob, warnings = compiler.compile_with_warnings(program.encode())
            if warnings:
                raise ValueError("unverified formula probe")
            return render(blob)

        actual = render((folder / "trial.pdf").read_bytes())
        if not np.array_equal(measure(source), actual):
            raise ValueError("baseline pixels differ")
        images.append(actual)
        controls.append(measure(hidden))
        manifests.append(hashlib.sha256(hidden.encode()).hexdigest())
    report = attribution(*images, *controls, [rects[f"R{i}"] for i in owned])
    if report["outside_changed_pixels"] != scope["outside_changed_pixels"]:
        raise ValueError("unreproducible change")
    report.update(controls=manifests, accepted=False)
    write(after / "attribution.json", report)
    Image.fromarray(np.hstack([*images, *controls])).save(after / "attribution.png")
    return report


if __name__ == "__main__":
    print(explain(*map(Path, sys.argv[1:])))
