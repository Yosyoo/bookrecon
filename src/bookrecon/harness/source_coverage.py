"""Independent source fragments for semantic composition and PDF content checks."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from ..typst_engine.literals import escape_plain_segment

_CJK = re.compile(r"[\u4e00-\u9fff]")
_TEXT = {"text", "title", "aside", "caption", "footnote", "source_note", "vertical_text", "reference", "abstract"}
_REF_START = re.compile(r"\{\{\s*T(?:\d|\b|<)", re.IGNORECASE)
_REF_LINE = re.compile(
    r"(?P<wrapper>#(?:noindent|center-line|right-line)\[)?[ \t]*"
    r"\{\{[ \t]*(?P<ids>T[1-9]\d*(?:[ \t]+T[1-9]\d*)*)[ \t]*\}\}[ \t]*(?(wrapper)\])"
)


@dataclass(frozen=True)
class Fragment:
    id: str
    text: str
    box: tuple[float, float, float, float]
    role: str
    region: int
    confidence: float

    @property
    def key(self) -> str:
        return "".join(_CJK.findall(self.text))


def collect_fragments(page: dict, layout: list[dict]) -> list[Fragment]:
    """Use one unique containing region. Abstain on mixed, unclassified and watermark boxes."""
    raw = page.get("source_fragments") or []
    counts = Counter(row.get("id") for row in raw)
    artifacts = [ln["source_bbox_bp"] for ln in page.get("lines", [])
                 if ln.get("is_watermark_artifact") and ln.get("source_bbox_bp")]
    result = []
    for item in raw:
        fid = item.get("id") or ""
        box = tuple(item.get("bbox_bp") or ())
        if not re.fullmatch(r"T[1-9]\d*", fid) or counts[fid] != 1 or len(box) != 4:
            continue
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box):
            continue
        x0, y0, x1, y1 = box
        if x0 >= x1 or y0 >= y1 or not _CJK.search(item.get("text") or ""):
            continue
        x, y = (x0+x1)/2, (y0+y1)/2
        if any(a <= x <= c and b <= y <= d for a, b, c, d in artifacts):
            continue
        hits = []
        for idx, region in enumerate(layout, 1):
            if not region.get("bbox_bp") or len(region["bbox_bp"]) != 4:
                continue
            a, b, c, d = region["bbox_bp"]
            if a <= x <= c and b <= y <= d and min(x1, c) - max(a, x0) > (x1-x0)/2:
                hits.append((idx, region.get("role")))
        if len(hits) == 1 and hits[0][1] in _TEXT:
            idx, role = hits[0]
            confidence = item.get("confidence")
            if isinstance(confidence, (float, int)) and 0 <= confidence <= 1:
                result.append(Fragment(fid, item["text"], box, role, idx, confidence))
    return result


def coverage(fragments: Sequence[Fragment], glyphs: str) -> list[dict]:
    """Compare page-local CJK sequences in PDF execution order, including spill pages.

    Repeated phrases share a count. A deficit cannot say which occurrence was lost.
    A single changed character or line break should not imply wholesale omission.
    """
    if not fragments:
        return []
    rendered = "".join(_CJK.findall(glyphs))
    groups = defaultdict(list)
    for f in fragments:
        groups[f.key].append(f)
    ledger = []
    for key, members in groups.items():
        expected = sum(other.count(key) * len(items) for other, items in groups.items())
        hits = rendered.count(key)
        state = "unknown"
        if len(key) >= 4 and all(f.confidence >= 0.90 for f in members):
            if hits == expected:
                state = "observed"
            elif hits == 0:
                # One substitution leaves an intact half. Common short substrings
                # elsewhere on a page cannot by themselves account for a long phrase.
                span = len(key) // 2
                if not any(key[i:i+span] in rendered for i in range(len(key)-span+1)):
                    state = "missing"
            elif hits < expected and len(members) > 1 and expected == len(members):
                state = "missing"
            elif hits > expected and len(key) >= 8 and len(set(key)) >= 4:
                state = "duplicate"
        ledger.append({"ids": [f.id for f in members], "expected": expected, "observed": hits, "state": state})
    return ledger


def issues(ledger: list[dict]) -> list[str]:
    """Keep identities AND outstanding counts in the candidate partial order."""
    return [
        row["state"] + ":" + ",".join(row["ids"])
        for row in ledger if row["state"] in {"missing", "duplicate"}
        for _ in range(min(len(row["ids"]), row["expected"] - row["observed"])
                       if row["state"] == "missing" else row["observed"] - row["expected"])
    ]


def expand_references(plan, fragments: list[Fragment]):
    """Expand only explicitly selected plain OCR spans, never coordinates or executable markup."""
    by_id = {f.id: f for f in fragments}
    used = set()
    blocks = []
    for block in plan.blocks:
        if block.role == "code":
            blocks.append(block)
            continue
        if used.intersection(block.source_ids):
            raise ValueError("Repeated source reference")
        used.update(block.source_ids)
        if not _REF_START.search(block.text):
            blocks.append(block)
            continue
        if block.role not in {"paragraph", "rich", "columns", "exercise", "heading", "side-left", "side-right",
                              "blockquote", "indent-quote"}:
            raise ValueError("Source reference requires a prose block")
        ids = list(block.source_ids)

        def expand(match, ids=ids):
            parts = []
            for fid in match["ids"].split():
                if fid not in by_id or fid in used:
                    raise ValueError("Unknown or repeated source reference")
                f = by_id[fid]
                if f.confidence < 0.9 or "\n" in f.text or "\r" in f.text:
                    raise ValueError("Unreliable source reference")
                used.add(fid)
                ids.append(fid)
                parts.append(f.text.strip())
            plain = escape_plain_segment("".join(parts))
            # Block-level Typst syntax must not turn OCR into a list, comment or heading.
            plain = re.sub(r"^([=+\-/])", r"\\\1", plain)
            return plain.replace("//", r"\/\/").replace("/*", r"\/\*")

        lines = []
        for line in block.text.splitlines():
            if _REF_START.search(line):
                match = _REF_LINE.fullmatch(line.strip())
                if not match:
                    raise ValueError("Use a complete source reference on its own line or inside one alignment macro")
                line = expand(match)
                if match["wrapper"]:
                    line = match["wrapper"] + line + "]"
            lines.append(line)
        text = "\n".join(lines)
        blocks.append(block.model_copy(update={"text": text, "source_ids": ids}))
    return plan.model_copy(update={"blocks": blocks}) if used else plan
