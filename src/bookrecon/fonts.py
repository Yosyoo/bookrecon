"""File-based font registry and embedding/coverage preflight.

The registry deliberately records physical files and collection face indices. A
font family name resolved by the host is not a reproducible rendering input.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from fontTools.ttLib import TTCollection, TTFont

from .models import FontSpec, StyleSpec


class FontError(ValueError):
    """A font cannot be used without changing or losing the requested text."""


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=256)
def _inspect(
    path: str, mtime_ns: int, size: int, face_index: int
) -> tuple[frozenset[int], str, int]:
    del mtime_ns, size  # Part of the cache key, so replacements invalidate it.
    source = Path(path)
    with source.open("rb") as stream:
        collection = stream.read(4) == b"ttcf"
    if face_index < 0:
        raise FontError("Font face_index must be non-negative")
    if collection:
        with TTCollection(source, lazy=True) as fonts:
            if face_index >= len(fonts.fonts):
                raise FontError(f"{source.name}: collection has no face {face_index}")
    elif face_index:
        raise FontError(f"{source.name}: face_index is only valid for a font collection")
    font = TTFont(source, fontNumber=face_index if collection else -1, lazy=True)
    try:
        family = font["name"].getDebugName(1) or source.stem
        fs_type = int(getattr(font.get("OS/2"), "fsType", 0))
        return frozenset((font.getBestCmap() or {}).keys()), family, fs_type
    finally:
        font.close()


def validate_font(spec: FontSpec) -> set[int]:
    """Validate identity, face, embedding rights and return Unicode coverage."""
    path = Path(spec.path).expanduser().resolve()
    if not path.is_file():
        raise FontError(f"Font {spec.id!r} does not exist: {path}")
    if spec.sha256 and file_sha256(path) != spec.sha256:
        raise FontError(f"Font {spec.id!r} hash changed; refresh the font registry")
    stat = path.stat()
    try:
        cmap, _, fs_type = _inspect(str(path), stat.st_mtime_ns, stat.st_size, spec.face_index)
    except FontError:
        raise
    except Exception as exc:
        raise FontError(f"Cannot read font {spec.id!r}: {exc}") from exc
    if fs_type & 0x0002:
        raise FontError(f"Font {spec.id!r} declares restricted embedding")
    if fs_type & 0x0100:
        raise FontError(f"Font {spec.id!r} forbids the subset embedding used by this renderer")
    if fs_type & 0x0200:
        raise FontError(f"Font {spec.id!r} allows bitmap-only embedding")
    if not cmap:
        raise FontError(f"Font {spec.id!r} has no Unicode character map")
    return set(cmap)


@lru_cache(maxsize=64)
def _kpsewhich(filename: str) -> Path | None:
    binary = shutil.which("kpsewhich")
    if binary is None and Path("/Library/TeX/texbin/kpsewhich").is_file():
        binary = "/Library/TeX/texbin/kpsewhich"
    if binary:
        # MiKTeX may otherwise launch a package installer for absent fonts.
        args = ["--disable-installer"] if "miktex" in binary.lower() else []
        try:
            result = subprocess.run(
                [binary, *args, filename], check=False, capture_output=True, text=True, timeout=3
            )
        except (OSError, subprocess.TimeoutExpired, UnicodeError):
            return None
        candidate = Path(result.stdout.strip())
        if result.returncode == 0 and candidate.is_file():
            return candidate
    return None


def _font_spec(identifier: str, path: Path, role: str, face_index: int = 0) -> FontSpec:
    path = path.expanduser().resolve()
    stat = path.stat()
    _, family, _ = _inspect(str(path), stat.st_mtime_ns, stat.st_size, face_index)
    spec = FontSpec(
        id=identifier,
        path=str(path),
        sha256=file_sha256(path),
        face_index=face_index,
        family=family,
        role=role,
    )
    validate_font(spec)
    return spec


def discover_fonts(extra_paths: Iterable[str | Path] | None = None) -> dict[str, FontSpec]:
    """Discover conservative defaults plus explicitly supplied local fonts.

    Source Han is preferred on this host. Fandol and TeX Gyre, distributed with
    TeX Live, provide a portable fallback. No fonts are installed or downloaded.
    """
    roots = [
        Path(__file__).resolve().parents[2] / "fonts",
        Path.home() / "Library/Fonts",
        Path("/Library/Fonts"),
        Path("/usr/share/fonts/opentype"),
        Path.home() / ".local/share/fonts",
    ]
    defaults = [
        (
            "cjk-serif",
            "cjk",
            ["SourceHanSerifCN-Regular.otf", "NotoSerifCJK-Regular.ttc", "FandolSong-Regular.otf"],
        ),
        (
            "cjk-sans",
            "cjk",
            ["SourceHanSansCN-Regular.otf", "NotoSansCJK-Regular.ttc", "FandolHei-Regular.otf"],
        ),
        ("cjk-serif-semibold", "cjk", ["SourceHanSerifCN-SemiBold.otf", "FandolSong-Bold.otf"]),
        ("cjk-sans-bold", "cjk", ["SourceHanSansCN-Bold.otf", "FandolHei-Bold.otf"]),
        ("cjk-kai", "cjk", ["FangZhengKaiTi-GBK-1.ttf", "FandolKai-Regular.otf"]),
        ("latin-serif", "latin", ["texgyretermes-regular.otf", "lmroman10-regular.otf"]),
        ("latin-serif-bold", "latin", ["texgyretermes-bold.otf", "lmroman10-bold.otf"]),
        ("latin-serif-italic", "latin", ["texgyretermes-italic.otf", "lmroman10-italic.otf"]),
        ("math-serif", "math", ["texgyretermes-math.otf", "latinmodern-math.otf"]),
        ("math-xits", "math", ["XITSMath-Regular.otf"]),
    ]
    registry: dict[str, FontSpec] = {}
    for identifier, role, filenames in defaults:
        for filename in filenames:
            path = next((root / filename for root in roots if (root / filename).is_file()), None)
            if path is None:
                path = _kpsewhich(filename)
            if path is not None:
                try:
                    registry[identifier] = _font_spec(identifier, path, role)
                except (FontError, OSError):
                    continue
                break
    for entry in extra_paths or []:
        path = Path(entry).expanduser().resolve()
        if not path.exists():
            raise FontError(f"Font search path does not exist: {path}")
        files = (
            [path]
            if path.is_file()
            else sorted(
                p for p in path.rglob("*") if p.suffix.lower() in {".ttf", ".otf", ".ttc", ".otc"}
            )
        )
        for candidate in files:
            if candidate.suffix.lower() not in {".ttf", ".otf", ".ttc", ".otc"}:
                continue
            with candidate.open("rb") as stream:
                is_collection = stream.read(4) == b"ttcf"
            face_count = 1
            if is_collection:
                with TTCollection(candidate, lazy=True) as collection:
                    face_count = len(collection.fonts)
            digest = file_sha256(candidate)
            for face_index in range(face_count):
                stat = candidate.stat()
                cmap, _, _ = _inspect(str(candidate), stat.st_mtime_ns, stat.st_size, face_index)
                name = candidate.stem.lower()
                role = "math" if "math" in name else ("cjk" if 0x4E00 in cmap else "latin")
                identifier = f"local-{digest[:12]}-{face_index}"
                if any(
                    f.sha256 == digest and f.face_index == face_index for f in registry.values()
                ):
                    continue
                registry[identifier] = _font_spec(identifier, candidate, role, face_index)
    return registry


def default_styles(fonts: dict[str, FontSpec]) -> dict[str, StyleSpec]:
    def pick(preferred: str, role: str) -> str:
        if preferred in fonts:
            return preferred
        candidates = [key for key, spec in fonts.items() if spec.role == role]
        if not candidates:
            raise FontError(f"No {role} font available; provide an explicit font path")
        return candidates[0]

    common = {
        "cjk_font": pick("cjk-serif", "cjk"),
        "latin_font": pick("latin-serif", "latin"),
        "math_font": pick("math-serif", "math"),
    }
    return {
        "body": StyleSpec(id="body", **common, size=10, role="body"),
        "heading": StyleSpec(
            id="heading",
            **{
                **common,
                "cjk_font": pick("cjk-sans-bold", "cjk"),
                "latin_font": pick("latin-serif-bold", "latin"),
            },
            size=16,
            role="heading",
        ),
        "footnote": StyleSpec(id="footnote", **common, size=8, role="footnote"),
        "caption": StyleSpec(id="caption", **common, size=8.5, role="caption"),
        "header": StyleSpec(id="header", **common, size=8, role="header"),
    }
