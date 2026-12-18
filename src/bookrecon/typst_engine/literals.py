"""Typst string encoding shared by typography probes and compilation."""


def encode_typst_string_literal(text: str) -> str:
    """Encode arbitrary text into a guaranteed-safe Typst string literal using `\\u{...}` escapes."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if ch in ('"', "\\") or code < 0x20:
            out.append(f"\\u{{{code:x}}}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def escape_plain_segment(t: str) -> str:
    """Escape Typst content metacharacters in plain text segments."""
    for ch in ("\\", "#", "$", "*", "_", "[", "]", "<", ">", "@", "~", "`"):
        t = t.replace(ch, f"\\{ch}")
    return t
