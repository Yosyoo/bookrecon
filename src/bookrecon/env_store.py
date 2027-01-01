"""Local gitignored `.env` persistence for BookRecon credentials and model settings."""

from __future__ import annotations

import os
import re
from pathlib import Path
from uuid import uuid4

ENV_FILE_OVERRIDE_VAR = "BOOKRECON_ENV_FILE"
_VALID_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ASSIGNMENT_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")


def _project_root() -> Path | None:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file():
        return candidate
    return None


def resolve_env_file(path: str | Path | None = None, *, for_write: bool = False) -> Path | None:
    """Resolve the `.env` file path.

    Returns ``None`` when ``BOOKRECON_ENV_FILE`` is explicitly set to an empty string.
    """
    if path is not None:
        return Path(path)
    override = os.environ.get(ENV_FILE_OVERRIDE_VAR)
    if override is not None:
        cleaned = override.strip()
        return Path(cleaned) if cleaned else None
    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        return cwd_env
    root = _project_root()
    if for_write:
        if (Path.cwd() / "pyproject.toml").is_file() or root is None:
            return cwd_env
        return root / ".env"
    if root is not None:
        root_env = root / ".env"
        if root_env.is_file():
            return root_env
    return cwd_env


def _unquote_value(raw: str) -> str:
    value = raw.strip()
    if not value:
        return ""
    if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
        return value[1:-1]
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        inner = value[1:-1]
        out: list[str] = []
        i = 0
        while i < len(inner):
            ch = inner[i]
            if ch == "\\" and i + 1 < len(inner):
                nxt = inner[i + 1]
                out.append({"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}.get(nxt, nxt))
                i += 2
            else:
                out.append(ch)
                i += 1
        return "".join(out)
    # Strip trailing inline comment preceded by whitespace on unquoted values.
    for idx in range(1, len(value)):
        if value[idx] == "#" and value[idx - 1].isspace():
            return value[:idx].rstrip()
    return value


def parse_env_text(text: str) -> dict[str, str]:
    """Parse `.env` contents into a key-value dictionary."""
    result: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT_RE.match(line)
        if not match:
            continue
        key, raw_val = match.group(1), match.group(2)
        result[key] = _unquote_value(raw_val)
    return result


def read_env_file(path: str | Path | None = None) -> dict[str, str]:
    """Read key-value pairs from the resolved `.env` file, or `{}` if absent/disabled."""
    target = resolve_env_file(path, for_write=False)
    if target is None or not target.is_file():
        return {}
    try:
        return parse_env_text(target.read_text(encoding="utf-8"))
    except OSError:
        return {}


def _format_env_value(value: str) -> str:
    if "\n" in value or "\r" in value:
        raise ValueError("环境变量值不能包含换行符")
    needs_quotes = (
        not value
        or any(ch.isspace() for ch in value)
        or any(ch in value for ch in ('"', "'", "#", "$", "`", "\\"))
    )
    if not needs_quotes:
        return value
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def restrict_private_file(temp: Path) -> None:
    """Apply a protected Windows owner-only DACL before writing private data."""
    if os.name != "nt":
        return
    import ctypes as ct

    security = ct.WinDLL("advapi32", use_last_error=True)
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    descriptor = ct.c_void_p()
    # DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION
    if not security.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        "D:P(A;;FA;;;OW)", 1, ct.byref(descriptor), None
    ):
        raise ct.WinError(ct.get_last_error())
    try:
        if not security.SetFileSecurityW(str(temp), ct.c_uint32(0x80000004), descriptor):
            raise ct.WinError(ct.get_last_error())
    finally:
        kernel.LocalFree(descriptor)


def update_env_file(
    updates: dict[str, str | None],
    path: str | Path | None = None,
) -> Path:
    """Create a private temporary file before writing any values, then replace atomically."""
    target = resolve_env_file(path, for_write=True)
    if target is None:
        raise ValueError("已通过 BOOKRECON_ENV_FILE 禁用本地 .env 持久化")

    normalized: dict[str, str | None] = {}
    for key, val in updates.items():
        if not _VALID_KEY_RE.fullmatch(key):
            raise ValueError(f"无效的环境变量名: {key}")
        normalized[key] = None if val is None else str(val)

    existing_lines: list[str] = []
    if target.is_file():
        existing_lines = target.read_text(encoding="utf-8").splitlines()

    handled: set[str] = set()
    new_lines: list[str] = []
    for line in existing_lines:
        match = _ASSIGNMENT_RE.match(line)
        if match and match.group(1) in normalized:
            key = match.group(1)
            if key in handled:
                continue
            handled.add(key)
            val = normalized[key]
            if val is not None:
                new_lines.append(f"{key}={_format_env_value(val)}")
            continue
        new_lines.append(line)

    for key, val in normalized.items():
        if key not in handled and val is not None:
            new_lines.append(f"{key}={_format_env_value(val)}")

    content = ("\n".join(new_lines) + "\n") if new_lines else ""
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.parent / f".{target.name}.{uuid4().hex}.tmp"
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            restrict_private_file(temp)
            handle.write(content)
        os.replace(temp, target)
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return target
