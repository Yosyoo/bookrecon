"""Common representation for page-plan and IR equations."""

import re

MATH_CALL = re.compile(r"#(mi|mitex)\(\s*`([^`]+)`\s*\)")


def raw_latex(value: str) -> str:
    """Accept bare LaTeX or one complete MiTeX call. Never nest Typst markup."""
    body = value.strip()
    match = MATH_CALL.fullmatch(body)
    if match:
        body = match[2].strip()
    if not body or "`" in body or re.search(r"#(?:mi|mitex)\s*\(", body):
        raise ValueError("Expected raw LaTeX")
    return body


def math_call(value: str, *, display: bool) -> str:
    name = "mitex" if display else "mi"
    return f"#{name}(`{raw_latex(value)}`)"
