"""Versioned cache of a source book's locked theme, with a commit marker."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path

from ..util import file_hash, stable_hash, write_json

REQUIRED = {"hierarchy_spec.json", "font_palette.json", "book_theme.typ"}


def theme_directory(
    root: Path, source_hash: str, model: str, mitex: bool, *, excluded: Sequence[int] = (),
) -> Path:
    scope = ["page-plan-v5", source_hash, model, mitex]
    if excluded:
        scope.append(sorted(set(excluded)))
    return root / stable_hash(scope)


def valid_theme(folder: Path, source_hash: str) -> bool:
    try:
        meta = json.loads((folder / "manifest.json").read_text())
        files = meta["files"]
        return (
            meta["source_sha256"] == source_hash
            and REQUIRED.issubset(files)
            and all(
                (folder / name).resolve().is_relative_to(folder.resolve())
                and file_hash(folder / name) == expected
                for name, expected in files.items()
            )
        )
    except (ValueError, OSError, TypeError, KeyError, AttributeError):
        return False


def publish_theme(source: Path, folder: Path, source_hash: str) -> None:
    folder.mkdir(exist_ok=True, parents=True)
    names = sorted(REQUIRED)
    for name in ("whole_book_census.json", "template.json", "discovery.json", "book_design.json",
                 "role_font_matches.json", "style_dictionary.json"):
        if (source / name).is_file():
            names.append(name)
    names.extend(
        str(p.relative_to(source)) for p in (source / "assets").glob("master_header_logo_*.svg")
    )
    files = {}
    for name in names:
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target)
        files[name] = file_hash(source / name)
    write_json(folder / "manifest.json", {"source_sha256": source_hash, "files": files})


def require_manifest(folder: Path | None, source_hash: str, expected: str) -> None:
    if (
        folder is None
        or not valid_theme(folder, source_hash)
        or file_hash(folder / "manifest.json") != expected
    ):
        raise ValueError("Frozen theme missing, changed or incompatible with this run")
