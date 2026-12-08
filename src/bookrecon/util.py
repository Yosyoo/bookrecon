from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temp.replace(path)


def executable(name: str) -> str:
    result = shutil.which(name)
    if result:
        return result
    runtime = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies"
    candidates = [
        runtime / "native/poppler/poppler/bin" / name,
        runtime / "native/poppler/bin" / name,
        runtime / "bin/override" / name,
        Path("/Library/TeX/texbin") / name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(f"Required executable not found: {name}")


def parse_pages(value: str, page_count: int | None = None) -> list[int]:
    if value == "all":
        if page_count is None:
            raise ValueError("Page count required for all")
        return list(range(1, page_count + 1))
    pages: set[int] = set()
    for part in value.split(","):
        if "-" in part:
            first, last = map(int, part.split("-", 1))
            if first > last:
                raise ValueError(f"Reversed page range: {part}")
            pages.update(range(first, last + 1))
        else:
            pages.add(int(part))
    if not pages or min(pages) < 1 or (page_count and max(pages) > page_count):
        raise ValueError("Physical page number out of range")
    return sorted(pages)
