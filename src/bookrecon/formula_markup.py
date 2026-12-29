"""Common representation for page-plan and IR equations."""

import re

MATH_CALL = re.compile(r"#(mi|mitex)\(\s*`([^`]+)`\s*\)")


def raw_latex(value: str) -> str:
    """Accept bare LaTeX or one complete MiTeX call. Never nest Typst markup."""
    body = value.strip()
    match = MATH_CALL.fullmatch(body)
    if match:
        body = match[2].strip()
    # MiTeX already enters math mode. Delimiters left here would also trigger
    # Typst math rewriting inside the raw argument during hierarchy enforcement.
    for start, end in ((r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"), ("$", "$")):
        if body.startswith(start):
            if not body.endswith(end) or len(body) <= len(start) + len(end):
                raise ValueError("Expected raw LaTeX with a single complete formula")
            body = body[len(start):-len(end)].strip()
            break
    if (not body or "`" in body or re.search(r"#(?:mi|mitex)\s*\(", body)
            or re.search(r"(?<!\\)(?:\\[][()]|\$)", body)):
        raise ValueError("Expected raw LaTeX")
    return normalize_math_dialect(body)


def math_call(value: str, *, display: bool) -> str:
    name = "mitex" if display else "mi"
    return f"#{name}(`{raw_latex(value)}`)"


# Typst tokens that MiTeX would silently render as a chain of Latin letters.
# Only normalize standalone grammar constructs in command-free math. Do not
# reinterpret LaTeX commands, identifiers in prose, or text/operator arguments.
_TYPST_RELATIONS = {
    "subset.eq": r"\subseteq", "supset.eq": r"\supseteq", "in.not": r"\notin",
    "->": r"\to", ">=": r"\geq", "<=": r"\leq", "!=": r"\neq",
}
_RELATION = re.compile(
    r"(?<![A-Za-z.])(" + "|".join(map(re.escape, _TYPST_RELATIONS)) + r")(?![A-Za-z.])"
)
_GREEK = re.compile(
    r"(?<![A-Za-z])(?:alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|mu|nu|"
    r"xi|pi|rho|sigma|tau|upsilon|phi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|"
    r"Upsilon|Phi|Psi|Omega)(?![A-Za-z])"
)
_BOLD_UPRIGHT = re.compile(r"\bbold\(\s*upright\(\s*([A-Za-z])\s*\)\s*\)")
_ACCENT = re.compile(r"\b(overline|underline|hat|tilde)\(([A-Za-z]+)\)")


def normalize_math_dialect(body: str) -> str:
    """Recover a restricted Typst grammar inside a LaTeX slot, never arbitrary markup."""
    if re.search(r'[\\`"#$%{}]', body):
        return body
    body = _BOLD_UPRIGHT.sub(r"\\mathbf{\1}", body)
    body = _ACCENT.sub(r"\\\1{\2}", body)
    body = _RELATION.sub(lambda m: _TYPST_RELATIONS[m[0]], body)
    body = re.sub(r"([_^])perp(?![A-Za-z])", r"\1{\\perp}", body)
    # Short names can equally be products of two scalar variables. Do not
    # reinterpret those unless a distinct math construct confirms the dialect.
    if "\\" in body or re.search(r"\s+in\s+", body):
        body = _GREEK.sub(lambda m: "\\" + m[0], body)
    elif _GREEK.fullmatch(body) and len(body) >= 4:
        body = "\\" + body
    return re.sub(r"(?<=\S)\s+in\s+(?=\S)", r" \\in ", body)


_TAGGED_DISPLAY = re.compile(
    r"#eq-tag\(\s*tag:\s*\[([\w.() +−–-]+)\]\s*\)\s*\[\s*#mitex\(\s*`([^`]+)`\s*\)\s*\]"
)
_DELIMITED = re.compile(
    r"`[^`]*`"
    r"|(?<!\\)\\\((?P<inline>[^`\n]+?)(?<!\\)\\\)"
    r"|(?<!\\)\\\[(?P<display>[^`]+?)(?<!\\)\\\]"
    r"|(?<![\\$])\$(?!\$)(?P<dollar>[^$`\n#]*?)(?<!\\)\$(?!\$)"
)


def display_latex(value: str) -> str:
    """Turn a complete, single tagged display into the equation slot representation."""
    match = _TAGGED_DISPLAY.fullmatch(value.strip())
    if match and match[1].strip() and r"\tag" not in match[2]:
        return raw_latex(match[2]) + r"\tag{" + match[1].strip() + "}"
    return raw_latex(value)


def normalize_formula_spans(value: str) -> str:
    """Recognize LaTeX commands before Typst can interpret backslashes as escapes."""
    def convert(m: re.Match) -> str:
        for key in ("inline", "display"):
            if m[key] is not None:
                return math_call(m[key], display=key == "display")
        body = m["dollar"]
        if not body or not re.search(r"\\[A-Za-z]+", body):
            return m[0]
        return math_call(body, display=body[0].isspace() and body[-1].isspace())

    text = _DELIMITED.sub(convert, value)
    return MATH_CALL.sub(lambda m: math_call(m[2], display=m[1] == "mitex"), text)
