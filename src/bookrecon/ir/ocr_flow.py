"""Assemble visual paragraph decisions without assigning scan lines to output lines."""

import itertools
import re

from .book import ContentStream, InlineRun


def join_fragments(pieces: list[str]) -> str:
    text = ""
    for piece in pieces:
        if (
            text
            and piece
            and re.search(r"[A-Za-z0-9.,;:!?)]$", text)
            and re.match(r"[A-Za-z0-9(]", piece)
        ):
            text += " "
        text += piece
    return text


def recover(pages):
    """Keep secondary streams and original OCR identities separate from body flow."""
    body = []
    others = {}
    previous = False
    seen = set()
    for page, rows, decision in pages:
        ids = [i for g in decision["groups"] for i in g["ids"]]
        if sorted(ids) != list(range(1, len(rows) + 1)) or page in seen:
            raise ValueError("incomplete or repeated source")
        seen.add(page)
        first = True
        for j, group in enumerate(decision["groups"]):
            role = group["role"]
            primary = role == "body"
            paragraphs = body if primary else []
            starts = set(group["starts"])
            if not starts.issubset(group["ids"]):
                raise ValueError("invalid paragraph boundary")
            for index, i in enumerate(group["ids"]):
                link = primary and first and previous and decision["continues"]
                if (index == 0 and not link) or (index and i in starts):
                    paragraphs.append([])
                paragraphs[-1].append((f"{page}:{i}", rows[i - 1][4]))
                if primary:
                    first = False
            if not primary:
                others[f"{page}:{j}"] = (role, paragraphs)
        previous = not first

    def stream(name, paragraphs):
        return ContentStream(
            role="body" if name == "body" else "aside",
            frames=[name],
            paragraphs=[
                [InlineRun(text=join_fragments([t for _, t in p]), source_ids=[k for k, _ in p])]
                for p in paragraphs
            ],
        )

    if not body:
        raise ValueError("no visual body stream")
    return stream("body", body), {k: (role, stream(k, p)) for k, (role, p) in others.items()}


def validate(ans, pages):
    if not isinstance(ans, list) or len(ans) != len(pages):
        raise ValueError("One object per input page required")
    for i, (a, page) in enumerate(zip(ans, pages, strict=True)):
        if (
            type(a["columns"]) is not int
            or not 1 <= a["columns"] <= 8
            or not 0 <= a["indent"] <= 8
            or type(a["continues"]) is not bool
        ):
            raise ValueError("Invalid columns, indent or continuation")
        seen = []
        for g in a["groups"]:
            ids = g["ids"]
            if (
                not isinstance(ids, list)
                or not ids
                or not isinstance(g["role"], str)
                or not g["role"]
                or not isinstance(g["starts"], list)
                or any(type(v) is not int for v in g["starts"])
                or not set(g["starts"]) <= set(ids)
            ):
                raise ValueError("Check starts and group ids")
            seen.extend(ids)
        expected = set(range(1, len(page) + 1))
        if any(type(x) is not int for x in seen) or sorted(seen) != sorted(expected):
            raise ValueError(
                f"Page {i + 1}: missing {expected - set(seen)}, extra or repeated {[x for x in seen if x not in expected or seen.count(x) > 1]}"
            )


def check_links(a, items):
    """Validate directed links after transparent notes and running matter are removed."""
    order = a["order"]
    if any(type(i) is not int for i in order) or sorted(order) != list(range(len(items))):
        raise ValueError("Invalid permutation")
    roles = [b["role"] for b in items]

    def role(i):
        if type(i) is not int or not 0 <= i < len(items):
            raise ValueError("Invalid reference")
        return roles[i]

    detached = set()
    for x, y in a["links"]:
        if role(x) != "footnote" or role(y) != "body":
            raise ValueError("Invalid note link")
        detached.add(x)
    path = [i for i in order if i not in detached and role(i) not in {"running", "folio"}]
    edges = set(itertools.pairwise(path))
    for x, y in a["joins"]:
        if role(x) != role(y) or role(x) not in {"body", "verse"} or (x, y) not in edges:
            raise ValueError("Invalid continuation")
    for i in a["inline"]:
        if role(i) != "formula" or not any(y == i and role(x) == "body" for x, y in edges):
            raise ValueError("Invalid inline formula")
