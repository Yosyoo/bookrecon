"""Model-selected layout blocks with immutable physical asset references."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator

from ..formula_markup import MATH_CALL, display_latex, normalize_formula_spans, raw_latex
from .text_regions import TextRegion

PlanErrorCategory = Literal[
    "empty_response",
    "truncated",
    "format_or_role",
    "invalid_reference",
    "duplicate_slot_or_figure",
    "invalid_patch_target",
    "compile_failed",
]


class PlanFailureFeedback(BaseModel):
    """Typed, sanitized failure summary for next-round retry (never stores raw VLM or book text)."""

    category: PlanErrorCategory
    code: str
    stage: Literal["compose", "patch", "compile"]
    round: int
    available_figures: list[str] = Field(default_factory=list)
    available_regions: list[str] = Field(default_factory=list)
    valid_block_targets: list[str] = Field(default_factory=list)


def classify_plan_error(
    exc: Exception | None,
    *,
    stage: Literal["compose", "patch", "compile"],
    round_num: int,
    raw_empty: bool = False,
    truncated: bool = False,
    available_figures: list[str] | None = None,
    available_regions: list[str] | None = None,
    valid_block_targets: list[str] | None = None,
) -> PlanFailureFeedback:
    """Map an exception into a safe, static `(category, code)` without echoing untrusted text."""
    figs = sorted(available_figures or [])
    regs = sorted(available_regions or [])
    targets = list(valid_block_targets or [])
    if raw_empty or truncated:
        return PlanFailureFeedback(
            category="truncated" if truncated else "empty_response",
            code="output_limit" if truncated else "empty_reply",
            stage=stage,
            round=round_num,
            available_figures=figs,
            available_regions=regs,
            valid_block_targets=targets,
        )
    if stage == "compile":
        return PlanFailureFeedback(
            category="compile_failed",
            code="typst_or_constraint_error",
            stage="compile",
            round=round_num,
            available_figures=figs,
            available_regions=regs,
            valid_block_targets=targets,
        )
    if isinstance(exc, ValidationError):
        return PlanFailureFeedback(
            category="format_or_role",
            code="invalid_equation_latex" if "Expected raw LaTeX" in str(exc) else "invalid_block_role",
            stage=stage,
            round=round_num,
            available_figures=figs,
            available_regions=regs,
            valid_block_targets=targets,
        )
    msg = str(exc or "")
    cat: PlanErrorCategory = "format_or_role"
    code = "malformed_plan"
    if "Expected complete parallel columns" in msg or "ColumnsNode expects" in msg:
        code = "incomplete_columns"
    elif "Malformed column figure" in msg:
        code = "invalid_column_figure"
    elif "Unknown figure reference" in msg:
        cat, code = "invalid_reference", "unknown_figure_ref"
    elif "Unknown region reference" in msg:
        cat, code = "invalid_reference", "unknown_region_ref"
    elif "Expected at most one region reference" in msg:
        cat, code = "invalid_reference", "invalid_region_ref_arity"
    elif "Invalid region unbind directive" in msg:
        cat, code = "invalid_reference", "invalid_unbind_directive"
    elif "empty_figure_refs" in msg:
        cat, code = "invalid_reference", "missing_figure_id"
    elif "Repeated figure" in msg or "duplicate_figure_ref" in msg:
        cat, code = "duplicate_slot_or_figure", "repeated_figure_ref"
    elif "Duplicate page slot" in msg:
        cat, code = "duplicate_slot_or_figure", "duplicate_header_or_footer"
    elif "Unexpected target on initial pass" in msg:
        cat, code = "invalid_patch_target", "unexpected_target_on_compose"
    elif "Unknown target" in msg:
        cat, code = "invalid_patch_target", "unknown_block_target"
    elif "Unknown formula block" in msg or "Unknown formula" in msg or "Ambiguous formula placement" in msg:
        cat, code = "invalid_patch_target", "unknown_formula_target"
    elif "Only header or footer slots can be deleted" in msg:
        cat, code = "invalid_patch_target", "delete_non_slot_forbidden"
    elif "Delete directive must have no refs or body" in msg:
        cat, code = "invalid_patch_target", "malformed_delete_directive"
    elif "Expected block records" in msg:
        cat, code = "format_or_role", "missing_block_markers"
    elif "Malformed block marker" in msg:
        cat, code = "format_or_role", "malformed_block_marker"
    elif "Malformed code fence" in msg:
        cat, code = "format_or_role", "malformed_code_fence"
    elif "Invalid page type" in msg:
        cat, code = "format_or_role", "invalid_page_type"
    elif "Use structural references" in msg:
        cat, code = "format_or_role", "forbidden_raw_macro"
    elif "Expected two or three parallel items" in msg:
        cat, code = "format_or_role", "invalid_columns_block"
    elif "Expected key-value or multi-column rows" in msg or "Empty kv block" in msg:
        cat, code = "format_or_role", "invalid_kv_block"
    elif "Expected raw LaTeX" in msg:
        cat, code = "format_or_role", "invalid_equation_latex"
    elif "Invalid figure row" in msg or "Expected one figure" in msg or "Unexpected figure text" in msg:
        cat, code = "format_or_role", "invalid_figure_block"
    elif "Missing page content" in msg:
        cat, code = "format_or_role", "missing_page_content"
    elif "Invalid text block" in msg:
        cat, code = "format_or_role", "invalid_text_block"
    return PlanFailureFeedback(
        category=cat,
        code=code,
        stage=stage,
        round=round_num,
        available_figures=figs,
        available_regions=regs,
        valid_block_targets=targets,
    )

PageType = Literal[
    "body",
    "frontmatter",
    "title",
    "copyright",
    "colophon",
    "toc",
    "index",
    "backmatter",
    "blank",
    "code",
    "other",
]
_VALID_PAGE_TYPES = frozenset(
    {
        "body",
        "frontmatter",
        "title",
        "copyright",
        "colophon",
        "toc",
        "index",
        "backmatter",
        "blank",
        "code",
        "other",
    }
)
_REGION_BINDABLE_ROLES = frozenset(
    {
        "paragraph",
        "heading",
        "exercise",
        "columns",
        "kv",
        "rich",
        "code",
        "anchored-top",
        "anchored-upper",
        "anchored-center",
        "anchored-lower",
        "anchored-bottom",
    }
)


def _alpha_depths(path: Path, bands: int = 8) -> tuple[list[float], list[float]]:
    """Conservative edge envelopes. Opaque assets retain their full rectangle."""
    if path.suffix.lower() != ".png":
        return [], []
    from PIL import Image

    with Image.open(path) as image:
        if "A" not in image.getbands() or image.height < bands:
            return [], []
        alpha = image.getchannel("A")
        w, h = image.size
        bounds = [
            alpha.crop((0, i*h//bands, w, ((i+1)*h+bands-1)//bands)).getbbox()
            for i in range(bands)
        ]
    return ([b[2]/w if b else 0.0 for b in bounds], [(w-b[0])/w if b else 0.0 for b in bounds])


class Figure(BaseModel):
    left_depths: list[float] = Field(default_factory=list)
    right_depths: list[float] = Field(default_factory=list)
    path: str
    box: tuple[float, float, float, float]
    caption: str



def figure_catalog(page: dict, assets: Path) -> dict[str, Figure]:
    result = {}
    for i, item in enumerate(page.get("nontext_blocks") or [], 1):
        if item.get("kind") == "table" or not item.get("asset_path"):
            continue
        name = Path(item["asset_path"]).name
        if not (assets / name).is_file():
            continue
        left, right = _alpha_depths(assets / name)
        result[f"F{i}"] = Figure(
            left_depths=left, right_depths=right,
            path=f"assets/{name}", box=item["bbox_bp"], caption=item.get("caption") or ""
        )
    return result


class Block(BaseModel):
    role: Literal[
        "margin-left",
        "margin-right",
        "header",
        "footer",
        "paragraph",
        "heading",
        "equation",
        "exercise",
        "columns",
        "kv",
        "row",
        "figure",
        "side-left",
        "side-right",
        "wrap-left",
        "wrap-right",
        "table",
        "rich",
        "code",
        "blank",
        "anchored-top",
        "anchored-upper",
        "anchored-center",
        "anchored-lower",
        "anchored-bottom",
    ]
    refs: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    unresolved_asset: bool = False
    text: str = ""

    @field_validator("text")
    @classmethod
    def _normalize_equation(cls, value: str, info: ValidationInfo) -> str:
        role = info.data.get("role")
        if role == "equation":
            return display_latex(value)
        if role in {"code", "blank", "figure", "row"}:
            return value
        return normalize_formula_spans(value)

    def formulas(self) -> list[tuple[bool, str]]:
        """Read logical formula slots from the editable plan."""
        if self.role == "equation":
            return [(True, raw_latex(self.text))]
        if self.role in {"code", "blank", "figure", "row"}:
            return []
        return [(m[1] == "mitex", m[2]) for m in MATH_CALL.finditer(self.text)]

    def region_ref(self, regions: dict[str, TextRegion] | None = None) -> str | None:
        if self.role in {"row", "figure", "side-left", "side-right", "wrap-left", "wrap-right"}:
            return None
        if not self.refs:
            return None
        if self.role not in _REGION_BINDABLE_ROLES:
            raise ValueError("Invalid text block")
        if len(self.refs) != 1 or not self.refs[0].startswith("R"):
            raise ValueError("Expected at most one region reference")
        rid = self.refs[0]
        if regions is None or rid not in regions:
            raise ValueError(f"Unknown region reference: {rid}")
        return rid


_PAGE_TYPE = re.compile(r"^@@page-type[ \t]+([a-z-]+)[ \t]*\n?", re.MULTILINE)
# Some model responses put an entire theme call on the marker line. Accept
# only the documented containers and boolean arguments, never arbitrary code.
_CONTAINER = frozenset({
    "example-block", "theorem-inline", "theorem-box", "quote-box", "blockquote", "indent-quote",
})
_MARK = re.compile(
    r"^@@(?:(B\d+) )?([a-z-]+)((?: (?:[FR]\d+|unbind))*)"
    r"((?:\([ \t]*(?:(?:top-rule|bottom-rule):[ \t]*(?:true|false),?[ \t]*){0,2}\))?\[)?[ \t]*$",
    re.MULTILINE,
)


def _extract_page_type(raw: str) -> tuple[PageType | None, str]:
    text = raw.strip()
    m = _PAGE_TYPE.match(text)
    if not m:
        return None, text
    ptype = m.group(1)
    if ptype not in _VALID_PAGE_TYPES:
        raise ValueError(f"Invalid page type: {ptype}")
    return ptype, text[m.end() :].strip()


def _records(raw: str, *, allow_delete: bool = False):
    """Newline protocol keeps LaTeX backslashes literal and avoids JSON escaping."""
    text = raw.strip()
    marks = list(_MARK.finditer(text))
    if not marks or marks[0].start() != 0:
        raise ValueError("Expected block records")
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else None
        body = text[m.end() : end].strip()
        role = m[2]
        if m[4] and (role not in _CONTAINER or (m[4].startswith("(") and role != "example-block")):
            raise ValueError("Malformed block marker")
        if role in _CONTAINER:
            if not body or (m[4] and not body.endswith("]")):
                raise ValueError("Malformed block marker")
            body = f"#{role}{m[4]}{body[:-1].rstrip()}]" if m[4] else f"#{role}[{body}]"
            role = "rich"
        if m[2] == "columns":
            # An explicit group terminator is valid only at the end of this record.
            body = re.sub(r"\n@@[ \t]*\Z", "", body).rstrip()
        if m[2] in {"paragraph", "rich"}:
            # A leader is a complete line box. An extra break adds a blank baseline.
            body = re.sub(r"(?m)^([ \t]*#leader-row\([^\n]*\]\[[^\n]*\])[ \t]*\\[ \t]*$", r"\1", body)
        if m[2] != "code" and re.search("^@@", body, re.MULTILINE):
            raise ValueError("Malformed block marker")
        if allow_delete and m[2] == "delete":
            if m[3].strip() or body:
                raise ValueError("Delete directive must have no refs or body")
            yield m[1], None
            continue
        yield m[1], Block(role=role, refs=m[3].split(), text=body)


class PagePlan(BaseModel):
    blocks: list[Block]
    figures: dict[str, Figure]
    regions: dict[str, TextRegion] = Field(default_factory=dict)
    page_type: PageType | None = None

    @classmethod
    def compose(
        cls,
        raw: str,
        figures: dict[str, Figure],
        regions: dict[str, TextRegion] | None = None,
    ) -> PagePlan:
        page_type, body = _extract_page_type(raw)
        records = list(_records(body))
        if any(target for target, _ in records):
            raise ValueError("Unexpected target on initial pass")
        blocks = [b for _, b in records]
        if any("unbind" in b.refs for b in blocks):
            raise ValueError("Invalid region unbind directive")
        return cls(
            blocks=blocks,
            figures=figures,
            regions=dict(regions or {}),
            page_type=page_type,
        )

    def compile(self) -> str:
        """Use the same IR compiler for syntax checks and production composition."""
        from ..ir import page_plan_to_ir
        from ..typst_engine.ir_compiler import compile_page_ir

        return compile_page_ir(page_plan_to_ir(self), figures=self.figures, regions=self.regions)

    def separate_figure_text(self) -> PagePlan:
        """An asset-only node cannot carry prose. Keep it editable without assuming ownership."""
        blocks = []
        for block in self.blocks:
            if block.role == "figure" and not block.refs and block.text.strip():
                marker = re.fullmatch(r"\{\{figure (F[1-9]\d*)\}\}", block.text.strip())
                if marker:
                    blocks.append(block.model_copy(update={"refs": [marker[1]], "text": ""}))
                elif "{{figure" not in block.text:
                    blocks.append(Block(role="paragraph", text=block.text, source_ids=block.source_ids,
                                        unresolved_asset=True))
                else:
                    raise ValueError("Malformed column figure")
            elif block.role in {"row", "figure"} and block.text.strip():
                blocks.append(block.model_copy(update={"text": ""}))
                blocks.append(Block(role="paragraph", text=block.text))
            else:
                blocks.append(block)
        return self.model_copy(update={"blocks": blocks}) if blocks != self.blocks else self

    def with_recovered_figures(self, roots) -> PagePlan:
        """Expose injected assets to numbered VLM edits while retaining page slots."""
        body_ids = [i for i, b in enumerate(self.blocks) if b.role not in {"header", "footer"}]
        if not any(n.id.startswith("B_rec_") for n in roots):
            return self
        body = []
        for node in roots:
            if node.id.startswith("B_rec_"):
                role = "row" if len(node.asset_refs) > 1 else "figure"
                body.append(Block(role=role, refs=node.asset_refs, text=""))
            elif re.fullmatch(r"B[1-9]\d*", node.id) and int(node.id[1:]) - 1 in body_ids:
                body.append(self.blocks[int(node.id[1:]) - 1])
            else:
                raise ValueError("Cannot map recovered IR to plan")
        return self.model_copy(update={"blocks": [
            *(b for b in self.blocks if b.role == "header"), *body,
            *(b for b in self.blocks if b.role == "footer"),
        ]})

    def unbound_assets(self) -> list[str]:
        return [f"B{i}" for i, b in enumerate(self.blocks, 1) if b.unresolved_asset]

    def numbered(self) -> str:
        lines: list[str] = []
        if self.page_type is not None:
            lines.append(f"@@page-type {self.page_type}")
        lines.extend(
            f"@@B{i} {b.role}{''.join(' ' + r for r in b.refs)}\n{b.text}"
            for i, b in enumerate(self.blocks, 1)
        )
        return "\n".join(lines)

    def patch(self, raw: str) -> PagePlan:
        # A formula-only edit cannot alter prose, neighbouring equations or block order.
        single = re.fullmatch(r"@@B([1-9]\d*)\.M([1-9]\d*) latex\n([^`]+)", raw.strip())
        if single:
            i, j = int(single[1]) - 1, int(single[2]) - 1
            if i >= len(self.blocks):
                raise ValueError("Unknown formula block")
            block = self.blocks[i]
            matches = block.formulas()
            if j >= len(matches) or not single[3].strip():
                raise ValueError("Unknown formula")
            updated = raw_latex(single[3])
            if block.role != "equation":
                original = list(MATH_CALL.finditer(block.text))
                if len(original) != len(matches):
                    raise ValueError("Ambiguous formula placement")
                a, b = original[j].span(2)
                updated = block.text[:a] + updated + block.text[b:]
            blocks = self.blocks.copy()
            blocks[i] = block.model_copy(update={"text": updated})
            return PagePlan(
                blocks=blocks,
                figures=self.figures,
                regions=self.regions,
                page_type=self.page_type,
            )
        new_page_type, body = _extract_page_type(raw)
        page_type = new_page_type if new_page_type is not None else self.page_type
        if not body and new_page_type is not None:
            return PagePlan(
                blocks=self.blocks.copy(),
                figures=self.figures,
                regions=self.regions,
                page_type=page_type,
            )
        replacements: dict[str, list[Block]] = {}
        valid_targets = {f"B{i}": self.blocks[i - 1] for i in range(1, len(self.blocks) + 1)}
        for target, block in _records(body, allow_delete=True):
            if not target or target not in valid_targets:
                raise ValueError("Unknown target")
            old_block = valid_targets[target]
            is_empty_slot_delete = block is None or (
                block.role in {"header", "footer"} and not block.text and not block.refs
            )
            if is_empty_slot_delete:
                if old_block.role not in {"header", "footer"}:
                    raise ValueError("Only header or footer slots can be deleted")
                replacements[target] = []
                continue
            # Protect existing region bindings on ordinary content edits; require explicit
            # `unbind` to clear or a new `R<id>` to rebind.
            if "unbind" in block.refs:
                if len(block.refs) != 1 or block.role not in _REGION_BINDABLE_ROLES:
                    raise ValueError("Invalid region unbind directive")
                block = block.model_copy(update={"refs": []})
            elif not block.refs and block.role in _REGION_BINDABLE_ROLES:
                old_region_refs = [r for r in old_block.refs if r.startswith("R")]
                if len(old_region_refs) == 1 and old_region_refs[0] in self.regions:
                    block = block.model_copy(update={"refs": list(old_region_refs)})
            replacements.setdefault(target, []).append(block)
        blocks = [
            new for i, old in enumerate(self.blocks, 1) for new in replacements.get(f"B{i}", [old])
        ]
        return PagePlan(
            blocks=blocks,
            figures=self.figures,
            regions=self.regions,
            page_type=page_type,
        )

    def evidence(self) -> dict:
        formulas = []
        region_bindings = []
        active_rid: str | None = None
        active_blocks: list[str] = []

        def _flush_binding() -> None:
            nonlocal active_rid, active_blocks
            if active_rid is not None and active_blocks and active_rid in self.regions:
                reg = self.regions[active_rid]
                region_bindings.append(
                    {
                        "region_id": active_rid,
                        "block_ids": list(active_blocks),
                        "left_offset_bp": reg.left_offset_bp,
                        "effective_left_offset_bp": reg.effective_left_offset_bp(),
                        "width_bp": reg.width_bp,
                        "font_size_pt": reg.font_size_pt,
                        "font_size_source": reg.font_size_source,
                        "char_pitch_pt": reg.char_pitch_pt,
                        "baseline_pitch_pt": reg.baseline_pitch_pt,
                        "first_line_indent_em": reg.first_line_indent_em,
                        "evidence_line_ids": list(reg.evidence_line_ids),
                        "reliable": reg.reliable,
                    }
                )
            active_rid = None
            active_blocks = []

        for i, b in enumerate(self.blocks, 1):
            for j, (display, latex) in enumerate(b.formulas(), 1):
                formulas.append({"id": f"B{i}.M{j}", "display": display, "latex": latex})
            rid = b.region_ref(self.regions)
            if rid is not None:
                if rid == active_rid:
                    active_blocks.append(f"B{i}")
                else:
                    _flush_binding()
                    active_rid = rid
                    active_blocks = [f"B{i}"]
            else:
                _flush_binding()
        _flush_binding()
        return {
            **self.model_dump(),
            "formulas": formulas,
            "region_bindings": region_bindings,
        }


_OUTER_FENCE = re.compile(r"^```[A-Za-z0-9_-]*[ \t]*\n(.*?)\n```$", re.DOTALL)
_LISTING = re.compile(
    r"(?m)^(@@(?:B\d+ )?rich(?: R\d+)?[ \t]*\n)"
    r"[\x60]{3}[\w.+-]*[ \t]*\n((?:(?![\x60]{3}|@@)[^\n]*\n)+)"
    r"[\x60]{3}[ \t]*(?=\s*(?:^@@|\Z))"
)
_CODE_FENCE = re.compile(
    r"(?m)^(@@(?:B\d+ )?code(?: R\d+)?[ \t]*\n)"
    r"[\x60]{3}[\w.+-]*[ \t]*\n((?:(?![\x60]{3})[^\n]*\n)*)"
    r"[\x60]{3}[ \t]*(?=\s*(?:^@@|\Z))"
)


def _literal_listing(match: re.Match[str]) -> str:
    # Encode literal content before marker parsing and Typst sanitization.
    # No source character can close the string or become a Typst directive.
    literal = "".join(f"\\u{{{ord(ch):x}}}" for ch in match[2][:-1])
    return match[1] + f'#raw("{literal}", block: true)'


def _unwrap_code_block_fence(match: re.Match[str]) -> str:
    return match[1] + match[2].rstrip("\n")


def unwrap_plan_response(raw: str | None) -> str:
    """Strictly unwrap a Stage 2 plan, Stage 3 patch, or compile-repair reply.

    Allows a standalone literal listing inside a rich/code record and ONE complete outer
    triple-backtick fence spanning the entire response. Rejects mixed prose + fence,
    multiple fences, or unclosed fences with `ValueError("Malformed code fence")` so no
    content is ever silently truncated.
    """
    s = (raw or "").strip()
    if not s:
        return ""
    if "```" not in s:
        return s
    m = _OUTER_FENCE.fullmatch(s)
    body = m.group(1).strip() if m else s
    if body.startswith("@@"):
        body = _CODE_FENCE.sub(_unwrap_code_block_fence, body)
        body = _LISTING.sub(_literal_listing, body)
    if "```" in body:
        raise ValueError("Malformed code fence")
    return body


def typst_error(exc: Exception) -> str:
    """Keep the error location, ignoring warnings that precede it."""
    diagnostic = getattr(exc, "diagnostic", "") or ""
    m = re.search(r"(?m)^error: [^\n]+\n[^\n]*?:(\d+):(\d+)", diagnostic)
    location = f"book.typ:{m[1]}:{m[2]}: " if m else ""
    return location + str(exc)[:400]


def recover_plan_references(plan: PagePlan) -> tuple[PagePlan, list[str]]:
    """Locally repair invalid/duplicate figure or region references without discarding valid page blocks.

    Returns `(repaired_plan, repair_notes)`. Never invents missing content; preserves all valid text
    and binds every available figure asset cleanly when unambiguous.
    """
    notes: list[str] = []
    avail_figs = sorted(
        plan.figures.keys(),
        key=lambda k: int(k[1:]) if k.startswith("F") and k[1:].isdigit() else 999,
    )
    avail_fig_set = set(avail_figs)
    avail_reg_set = set(plan.regions.keys())

    # A region identifier can never designate a figure. Reserve declared
    # assets before recovering unknown IDs, regardless of record order.
    raw_fig_refs = {
        ref for b in plan.blocks
        if b.role in {"row", "figure", "side-left", "side-right", "wrap-left", "wrap-right"}
        for ref in b.refs if ref.startswith("F")
    }
    nested = {ref for b in plan.blocks if b.role == "columns"
              for ref in re.findall(r"(?m)^[ \t]*\{\{figure (F[1-9]\d*)\}\}[ \t]*$", b.text)}
    reserved = (raw_fig_refs | nested) & avail_fig_set
    unknown = raw_fig_refs - avail_fig_set
    unused = avail_fig_set - reserved
    remap_table: dict[str, str] = {}
    if len(unknown) == len(unused) == 1:
        remap_table[next(iter(unknown))] = next(iter(unused))
        notes.append(f"remapped_figure_ids:{remap_table}")
    recover_as_group = bool(unknown and not reserved and len(unknown) == len(avail_figs) > 1)

    used_figs: set[str] = nested & avail_fig_set
    seen_slots: set[str] = set()
    repaired_blocks: list[Block] = []

    for b in plan.blocks:
        # Deduplicate header/footer slots (keep first valid slot)
        if b.role in {"header", "footer"}:
            if b.role in seen_slots:
                notes.append(f"dropped_duplicate_slot:{b.role}")
                continue
            seen_slots.add(b.role)
            repaired_blocks.append(b)
            continue

        if b.role in {"row", "figure", "side-left", "side-right", "wrap-left", "wrap-right"}:
            mapped_refs = [remap_table.get(r, r) for r in b.refs]
            kept_refs: list[str] = []
            for r in mapped_refs:
                if r in avail_fig_set and r not in used_figs:
                    kept_refs.append(r)
                    used_figs.add(r)
                elif r not in avail_fig_set:
                    notes.append(f"dropped_unknown_figure:{r}")
                else:
                    notes.append(f"dropped_duplicate_figure:{r}")

            if not kept_refs:
                if b.text.strip():
                    prose = b.text
                    if b.role.startswith("side-") and "{{figure}}" in prose:
                        prose = re.sub(r"(?m)^(?:\|\||\{\{figure\}\})[ \t]*$", "", prose).strip()
                    if prose:
                        repaired_blocks.append(Block(role="paragraph", refs=[], text=prose, source_ids=b.source_ids))
                    notes.append(f"downgraded_figure_block_to_paragraph:{b.role}")
                continue
            if b.role in {"figure", "row"} and b.text.strip():
                # Keep prose even if the number of surviving references changes the role.
                role = "figure" if len(kept_refs) == 1 else "row"
                repaired_blocks.append(Block(role=role, refs=kept_refs, text=""))
                repaired_blocks.append(Block(role="paragraph", refs=[], text=b.text))
                notes.append(f"split_attached_text_from_{b.role}")
                continue
            if b.role == "row" and len(kept_refs) == 1:
                repaired_blocks.append(Block(role="figure", refs=kept_refs, text=""))
                notes.append(f"downgraded_single_item_row_to_figure:{kept_refs[0]}")
                continue
            if b.role == "figure" and len(kept_refs) > 1:
                repaired_blocks.append(Block(role="row", refs=kept_refs, text=""))
                notes.append(f"promoted_multi_figure_to_row:{kept_refs}")
                continue
            if b.role in {"side-left", "side-right", "wrap-left", "wrap-right"} and len(kept_refs) > 1:
                repaired_blocks.append(b.model_copy(update={"refs": [kept_refs[0]]}))
                for extra_ref in kept_refs[1:]:
                    repaired_blocks.append(Block(role="figure", refs=[extra_ref], text=""))
                notes.append(f"split_extra_side_figure_refs:{kept_refs}")
                continue
            repaired_blocks.append(b.model_copy(update={"refs": kept_refs}))
            continue

        # Text / structured blocks: strip any invalid region ref instead of rejecting the block
        if b.refs:
            valid_r = [r for r in b.refs if r in avail_reg_set]
            if len(valid_r) > 1:
                valid_r = [valid_r[0]]
                notes.append(f"trimmed_extra_region_refs:{b.refs}")
            if valid_r != b.refs:
                notes.append(f"repaired_region_refs:{b.refs}->{valid_r}")
            repaired_blocks.append(b.model_copy(update={"refs": valid_r}))
        else:
            repaired_blocks.append(b)

    # Ensure no empty-body page if all non-slot blocks were dropped
    non_slot = [b for b in repaired_blocks if b.role not in {"header", "footer"}]
    # With multiple unknowns and no trustworthy bindings, keep every
    # asset standalone instead of guessing which paragraph it belongs to.
    if (not non_slot or recover_as_group) and avail_figs:
        for fid in avail_figs:
            if fid not in used_figs:
                repaired_blocks.append(Block(role="figure", refs=[fid], text=""))
                notes.append(f"appended_unreferenced_figure:{fid}")

    repaired = PagePlan(
        blocks=repaired_blocks,
        figures=plan.figures,
        regions=plan.regions,
        page_type=plan.page_type,
    )
    return repaired, notes


def fix_spacing_call(body: str) -> str:
    """Terminate spacing expressions before parenthesized markup, outside raw text."""
    parts = body.split("`")
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(
            r"(?<!\\)(#h\(\s*\d+(?:\.\d+)?(?:em|pt|mm|cm|fr|%)\s*\))(?=\()", r"\1;", parts[i]
        )
    return "`".join(parts)
