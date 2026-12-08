"""Recursive LaTeX-math to Typst-math translator for pure-vector Typst compilation."""

from __future__ import annotations

import re

# Direct LaTeX command -> Typst math symbol/operator map
_CMD_MAP: dict[str, str] = {
    # Greek lowercase
    "alpha": "alpha",
    "beta": "beta",
    "gamma": "gamma",
    "delta": "delta",
    "epsilon": "epsilon.alt",
    "varepsilon": "epsilon",
    "zeta": "zeta",
    "eta": "eta",
    "theta": "theta",
    "vartheta": "theta.alt",
    "iota": "iota",
    "kappa": "kappa",
    "lambda": "lambda",
    "mu": "mu",
    "nu": "nu",
    "xi": "xi",
    "pi": "pi",
    "varpi": "pi.alt",
    "rho": "rho",
    "varrho": "rho.alt",
    "sigma": "sigma",
    "varsigma": "sigma.alt",
    "tau": "tau",
    "upsilon": "upsilon",
    "phi": "phi.alt",
    "varphi": "phi",
    "chi": "chi",
    "psi": "psi",
    "omega": "omega",
    # Greek uppercase
    "Gamma": "Gamma",
    "Delta": "Delta",
    "Theta": "Theta",
    "Lambda": "Lambda",
    "Xi": "Xi",
    "Pi": "Pi",
    "Sigma": "Sigma",
    "Upsilon": "Upsilon",
    "Phi": "Phi",
    "Psi": "Psi",
    "Omega": "Omega",
    # Relations & operators
    "le": "<=",
    "leq": "<=",
    "leqslant": "lt.eq.slant",
    "ge": ">=",
    "geq": ">=",
    "geqslant": "gt.eq.slant",
    "ne": "!=",
    "neq": "!=",
    "approx": "approx",
    "sim": "tilde.op",
    "simeq": "tilde.eq",
    "cong": "tilde.equiv",
    "equiv": "equiv",
    "propto": "prop",
    "ll": "lt.double",
    "gg": "gt.double",
    "times": "times",
    "div": "div",
    "cdot": "dot.c",
    "ast": "ast.op",
    "star": "star.op",
    "circ": "circle.tiny",
    "bullet": "bullet",
    "pm": "plus.minus",
    "mp": "minus.plus",
    "oplus": "plus.o",
    "ominus": "minus.o",
    "otimes": "times.o",
    "odot": "dot.o",
    "to": "->",
    "rightarrow": "->",
    "leftarrow": "<-",
    "leftrightarrow": "<->",
    "Rightarrow": "=>",
    "Leftarrow": "<=",
    "Leftrightarrow": "<=>",
    "mapsto": "|->",
    "longrightarrow": "-->",
    "longleftarrow": "<--",
    # Set theory & logic
    "in": "in",
    "notin": "in.not",
    "ni": "in.rev",
    "subset": "subset",
    "supset": "supset",
    "subseteq": "subset.eq",
    "supseteq": "supset.eq",
    "cup": "union",
    "cap": "sect",
    "emptyset": "emptyset",
    "varnothing": "emptyset",
    "forall": "forall",
    "exists": "exists",
    "neg": "not",
    "land": "and",
    "lor": "or",
    "setminus": "without",
    # Calculus & big ops
    "int": "integral",
    "iint": "integral.double",
    "iiint": "integral.triple",
    "oint": "integral.cont",
    "sum": "sum",
    "prod": "product",
    "bigcup": "union.big",
    "bigcap": "sect.big",
    "infty": "infinity",
    "partial": "diff",
    "nabla": "nabla",
    "ell": "ell",
    "prime": "'",
    # Standard named functions
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "cot": "cot",
    "sec": "sec",
    "csc": "csc",
    "arcsin": "arcsin",
    "arccos": "arccos",
    "arctan": "arctan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "coth": "coth",
    "log": "log",
    "ln": "ln",
    "lg": "lg",
    "exp": "exp",
    "lim": "lim",
    "limsup": "limsup",
    "liminf": "liminf",
    "max": "max",
    "min": "min",
    "sup": "sup",
    "inf": "inf",
    "arg": "arg",
    "det": "det",
    "dim": "dim",
    "gcd": "gcd",
    "ker": "ker",
    # Dots & geometry & spacing
    "cdots": "dots.c",
    "ldots": "dots",
    "dots": "dots",
    "vdots": "dots.v",
    "ddots": "dots.down",
    "angle": "angle",
    "triangle": "triangle.t",
    "perp": "perp",
    "parallel": "parallel",
    "degree": "degree",
    "square": "square",
    "quad": "quad",
    "qquad": "wide",
    "enspace": "med",
    "thinspace": "thin",
    "displaystyle": "display",
    "textstyle": "inline",
    "limits": "",
    "nolimits": "",
    "not": "not",
    "mid": "mid",
    "vert": "|",
    "Vert": "||",
    "lvert": "|",
    "rvert": "|",
    "lVert": "||",
    "rVert": "||",
    "lbrace": "{",
    "rbrace": "}",
    "lbrack": "[",
    "rbrack": "]",
    "langle": "chevron.l",
    "rangle": "chevron.r",
    "lfloor": "floor.l",
    "rfloor": "floor.r",
    "lceil": "ceil.l",
    "rceil": "ceil.r",
    "backslash": "backslash",
    "colon": ":",
}

_BB_MAP = {"R": "RR", "N": "NN", "Z": "ZZ", "Q": "QQ", "C": "CC"}

_ACCENT_MAP = {
    "overline": "overline",
    "underline": "underline",
    "hat": "hat",
    "widehat": "hat",
    "bar": "macron",
    "vec": "arrow",
    "overrightarrow": "arrow",
    "dot": "dot",
    "ddot": "dot.double",
    "tilde": "tilde",
    "widetilde": "tilde",
}


def _read_braced(s: str, pos: int) -> tuple[str, int]:
    """Read `{...}` starting at or after whitespace from `pos`; if not `{`, read 1 token."""
    n = len(s)
    while pos < n and s[pos].isspace():
        pos += 1
    if pos >= n:
        return "", pos
    if s[pos] == "{":
        depth = 0
        start = pos + 1
        i = pos
        while i < n:
            ch = s[i]
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[start:i], i + 1
            i += 1
        return s[start:], n
    if s[pos] == "\\":
        m = re.match(r"\\[A-Za-z]+|\\.", s[pos:])
        if m:
            return m.group(0), pos + len(m.group(0))
    return s[pos], pos + 1


def _read_optional_bracket(s: str, pos: int) -> tuple[str | None, int]:
    n = len(s)
    i = pos
    while i < n and s[i].isspace():
        i += 1
    if i < n and s[i] == "[":
        depth = 0
        start = i + 1
        while i < n:
            if s[i] == "[":
                depth += 1
            elif s[i] == "]":
                depth -= 1
                if depth == 0:
                    return s[start:i], i + 1
            i += 1
    return None, pos


def _escape_top_level_commas(expr: str) -> str:
    """Escape top-level `,` inside a Typst `cases(...)` row as `\",\"` so Typst does not split it into extra rows!"""
    out: list[str] = []
    depth = 0
    in_quote = False
    for idx, ch in enumerate(expr):
        if ch == '"' and (idx == 0 or expr[idx - 1] != "\\"):
            in_quote = not in_quote
            out.append(ch)
            continue
        if in_quote:
            out.append(ch)
            continue
        if ch in "([{":
            depth += 1
            out.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            out.append(ch)
        elif ch == "," and depth == 0:
            out.append('","')
        else:
            out.append(ch)
    return "".join(out)


def _split_top_level(s: str, sep: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "\\" and i + 1 < n:
            if sep == r"\\" and depth == 0 and s[i : i + 2] == r"\\":
                parts.append("".join(buf))
                buf = []
                i += 2
                # Skip optional `[...]` row spacing after `\\`
                while i < n and s[i].isspace():
                    i += 1
                if i < n and s[i] == "[":
                    _, i = _read_optional_bracket(s, i)
                continue
            buf.append(s[i : i + 2])
            i += 2
            continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth = max(0, depth - 1)
        if sep != r"\\" and depth == 0 and s[i : i + len(sep)] == sep:
            parts.append("".join(buf))
            buf = []
            i += len(sep)
            continue
        buf.append(s[i])
        i += 1
    parts.append("".join(buf))
    return parts


def _convert_inner(src: str) -> str:
    """Recursively translate a LaTeX math expression into clean Typst math syntax."""
    s = src.strip()
    if not s:
        return ""

    # Normalize `\left\{ \begin{array|aligned|gathered} ... \end{...} \right.` -> `\begin{cases}...\end{cases}`
    s = re.sub(
        r"\\left\s*\\\{\s*\\begin\{array\}\{[lcr| ]+\}(.*?)\\end\{array\}(?:\s*\\right\s*\.)?",
        r"\\begin{cases}\1\\end{cases}",
        s,
        flags=re.DOTALL,
    )
    s = re.sub(
        r"\\left\s*\\\{\s*\\begin\{(aligned|gathered)\}(.*?)\\end\{\1\}(?:\s*\\right\s*\.)?",
        r"\\begin{cases}\2\\end{cases}",
        s,
        flags=re.DOTALL,
    )
    # Strip trailing `\tag{...}` (handled externally by equation frame!)
    s = re.sub(r"\\tag\{[^{}]*\}", "", s).strip()

    out: list[str] = []
    i = 0
    n = len(s)

    while i < n:
        ch = s[i]

        # Handle LaTeX commands
        if ch == "\\":
            if i + 1 >= n:
                break
            nxt = s[i + 1]
            # Control symbols
            if not nxt.isalpha():
                if nxt == "{":
                    out.append(" { ")
                elif nxt == "}":
                    out.append(" } ")
                elif nxt == ",":
                    out.append(" thin ")
                elif nxt in (";", ":"):
                    out.append(" med ")
                elif nxt == "!":
                    out.append("")
                elif nxt == " ":
                    out.append(" ")
                elif nxt == "|":
                    out.append(" || ")
                elif nxt == "\\":
                    out.append(" \\ ")
                else:
                    out.append(nxt)
                i += 2
                continue

            m = re.match(r"[A-Za-z]+", s[i + 1 :])
            assert m is not None
            cmd = m.group(0)
            i += 1 + len(cmd)

            # Environments: cases / matrix / pmatrix / bmatrix / aligned / array
            if cmd == "begin":
                env, i = _read_braced(s, i)
                end_tag = f"\\end{{{env}}}"
                end_pos = s.find(end_tag, i)
                if end_pos < 0:
                    body = s[i:]
                    i = n
                else:
                    body = s[i:end_pos]
                    i = end_pos + len(end_tag)
                if env == "array":
                    _, skip_col = _read_braced(body, 0)
                    body = body[skip_col:]
                rows = [r.strip() for r in _split_top_level(body, r"\\") if r.strip()]
                if env == "cases":
                    case_items = []
                    for r in rows:
                        cols = [_escape_top_level_commas(_convert_inner(c)) for c in _split_top_level(r, "&")]
                        case_items.append(" & ".join(cols))
                    out.append(" cases(" + ", ".join(case_items) + ") ")
                elif env in {"pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix", "matrix", "smallmatrix", "array"}:
                    delim = {
                        "pmatrix": '"("',
                        "bmatrix": '"["',
                        "Bmatrix": '"{"',
                        "vmatrix": '"|"',
                        "Vmatrix": '"||"',
                    }.get(env, "#none")
                    mat_rows = []
                    for r in rows:
                        cols = [_convert_inner(c) for c in _split_top_level(r, "&")]
                        mat_rows.append(", ".join(cols))
                    out.append(f" mat(delim: {delim}, " + "; ".join(mat_rows) + ") ")
                else:
                    # aligned / gathered
                    al_rows = []
                    for r in rows:
                        cols = [_convert_inner(c) for c in _split_top_level(r, "&")]
                        al_rows.append(" & ".join(cols))
                    out.append(" \\ ".join(al_rows))
                continue

            if cmd in {"frac", "dfrac", "tfrac", "cfrac"}:
                num, i = _read_braced(s, i)
                den, i = _read_braced(s, i)
                c_num = _convert_inner(num)
                c_den = _convert_inner(den)
                out.append(f" frac({c_num}, {c_den}) ")
                continue

            if cmd == "sqrt":
                opt, i = _read_optional_bracket(s, i)
                arg, i = _read_braced(s, i)
                c_arg = _convert_inner(arg)
                if opt is not None:
                    out.append(f" root({_convert_inner(opt)}, {c_arg}) ")
                else:
                    out.append(f" sqrt({c_arg}) ")
                continue

            if cmd in {"underbrace", "overbrace"}:
                base, i = _read_braced(s, i)
                c_base = _convert_inner(base)
                # Consume optional `_{...}` or `^{...}` label right after underbrace/overbrace
                while i < n and s[i].isspace():
                    i += 1
                lbl = ""
                if i < n and s[i] in ("_", "^"):
                    i += 1
                    lbl_raw, i = _read_braced(s, i)
                    lbl = _convert_inner(lbl_raw)
                if lbl:
                    out.append(f" {cmd}({c_base}, {lbl}) ")
                else:
                    out.append(f" {cmd}({c_base}) ")
                continue

            if cmd in {"text", "textrm", "textnormal", "mbox"}:
                txt, i = _read_braced(s, i)
                esc = txt.replace("\\", "\\\\").replace('"', '\\"')
                out.append(f' "{esc}" ')
                continue

            if cmd == "operatorname":
                op, i = _read_braced(s, i)
                esc = op.replace('"', '\\"')
                out.append(f' op("{esc}") ')
                continue

            if cmd in {"mathrm", "rm"}:
                arg, i = _read_braced(s, i)
                if arg.strip() == "d":
                    out.append(" dif ")
                else:
                    out.append(f" upright({_convert_inner(arg)}) ")
                continue

            if cmd in {"mathbf", "textbf"}:
                arg, i = _read_braced(s, i)
                out.append(f" bold(upright({_convert_inner(arg)})) ")
                continue

            if cmd == "boldsymbol":
                arg, i = _read_braced(s, i)
                out.append(f" bold({_convert_inner(arg)}) ")
                continue

            if cmd == "mathbb":
                arg, i = _read_braced(s, i)
                a = arg.strip()
                out.append(f" {_BB_MAP.get(a, f'bb({a})')} ")
                continue

            if cmd in {"mathcal", "mathscr"}:
                arg, i = _read_braced(s, i)
                out.append(f" cal({_convert_inner(arg)}) ")
                continue

            if cmd in _ACCENT_MAP:
                arg, i = _read_braced(s, i)
                out.append(f" {_ACCENT_MAP[cmd]}({_convert_inner(arg)}) ")
                continue

            if cmd in {"left", "right", "bigl", "bigr", "Bigl", "Bigr", "biggl", "biggr", "big", "Big", "bigg", "Bigg"}:
                while i < n and s[i].isspace():
                    i += 1
                if i < n:
                    if s[i] == ".":
                        i += 1
                    elif s[i] == "\\" and i + 1 < n and s[i + 1] in ("{", "}", "|"):
                        tok = "||" if s[i + 1] == "|" else s[i + 1]
                        out.append(f" {tok} ")
                        i += 2
                    elif s[i] in "()[]|":
                        out.append(f" {s[i]} ")
                        i += 1
                continue

            if cmd in {"binom", "dbinom", "tbinom"}:
                a, i = _read_braced(s, i)
                b, i = _read_braced(s, i)
                out.append(f" binom({_convert_inner(a)}, {_convert_inner(b)}) ")
                continue

            if cmd in {"overset", "underset", "stackrel"}:
                a, i = _read_braced(s, i)
                b, i = _read_braced(s, i)
                out.append(f" {_convert_inner(b)} ")
                continue

            if cmd in _CMD_MAP:
                mapped = _CMD_MAP[cmd]
                if mapped:
                    out.append(f" {mapped} ")
                continue

            # Unknown LaTeX command: render as upright operator if alphabetic
            out.append(f' op("{cmd}") ')
            continue

        # Subscripts & superscripts: wrap multi-token `{...}` as `(...)` in Typst,
        # and ensure a valid base exists so Typst never raises `unexpected hat/underscore`!
        if ch in ("_", "^"):
            i += 1
            arg, i = _read_braced(s, i)
            c_arg = _convert_inner(arg).strip()
            if not c_arg:
                continue
            prev_txt = "".join(out).rstrip()
            needs_base = (
                not prev_txt
                or prev_txt[-1] in "([,{;=+-<>&^_"
                or prev_txt.endswith(("..", "->"))
            )
            base_prefix = '""' if needs_base else ""
            if len(c_arg) <= 1 and c_arg.isalnum():
                out.append(f"{base_prefix}{ch}{c_arg}")
            else:
                out.append(f"{base_prefix}{ch}({c_arg})")
            continue

        # Grouping braces `{...}` -> clean inner expression
        if ch == "{":
            inner, i = _read_braced(s, i)
            out.append(f" {_convert_inner(inner)} ")
            continue
        if ch == "}":
            i += 1
            continue

        # Multi-letter ASCII identifiers in LaTeX math (e.g. `dx`, `uv`, `AB`, `km`) must be
        # spaced into single-letter math variables unless they're standard numbers/functions,
        # because Typst interprets adjacent letters like `uv` as an unknown symbol `uv`!
        if ch.isascii() and ch.isalpha():
            j = i
            while j < n and s[j].isascii() and s[j].isalpha():
                j += 1
            word = s[i:j]
            i = j
            if len(word) == 1 or word in {
                "sin", "cos", "tan", "cot", "ln", "log", "lg", "exp", "lim", "max", "min", "sgn", "det", "mod"
            }:
                out.append(f" {word} ")
            elif word in {"km", "cm", "mm", "kg"}:
                out.append(f' "{word}" ')
            else:
                # Split into individual math variables (`uv` -> `u v`, `dx` -> `d x`, `AB` -> `A B`)
                out.append(" " + " ".join(word) + " ")
            continue

        # Unicode math symbols directly in OCR text
        if ch == "≤" or ch == "⩽":
            out.append(" lt.eq.slant ")
        elif ch == "≥" or ch == "⩾":
            out.append(" gt.eq.slant ")
        elif ch == "≠":
            out.append(" != ")
        elif ch == "×":
            out.append(" times ")
        elif ch == "÷":
            out.append(" div ")
        elif ch == "±":
            out.append(" plus.minus ")
        elif ch == "·":
            out.append(" dot.c ")
        elif ch == "∞":
            out.append(" infinity ")
        elif ch == "→":
            out.append(" -> ")
        elif ch == "∈":
            out.append(" in ")
        elif ch == "∪":
            out.append(" union ")
        elif ch == "∩":
            out.append(" sect ")
        elif ch == "′":
            out.append("'")
        elif ch in "，；。：":
            # Quote CJK punctuation inside Typst math cleanly
            out.append(f' "{ch}" ')
        elif 0x4E00 <= ord(ch) <= 0x9FFF:
            # Quote any bare CJK ideograph run leaked inside math so Typst never treats it as an unknown variable
            j = i
            while j < n and (0x4E00 <= ord(s[j]) <= 0x9FFF or s[j] in "，。；：、（）"):
                j += 1
            out.append(f' "{s[i:j]}" ')
            i = j
            continue
        elif ch == '"':
            out.append("''")
        else:
            out.append(ch)
        i += 1

    res = "".join(out)
    res = re.sub(r"[ \t]{2,}", " ", res).strip()
    return res


def _balance_typst_delimiters(expr: str) -> str:
    """Quote any unmatched `(`, `)`, `[`, `]`, `{`, `}` in a Typst math expression."""
    stack: list[tuple[str, int]] = []
    unmatched: set[int] = set()
    in_quote = False
    pairs = {"(": ")", "[": "]", "{": "}"}
    close_to_open = {")": "(", "]": "[", "}": "{"}
    for idx, ch in enumerate(expr):
        if ch == '"' and (idx == 0 or expr[idx - 1] != "\\"):
            in_quote = not in_quote
            continue
        if in_quote:
            continue
        if ch in pairs:
            stack.append((ch, idx))
        elif ch in close_to_open:
            want = close_to_open[ch]
            if stack and stack[-1][0] == want:
                stack.pop()
            else:
                unmatched.add(idx)
    for _ch, idx in stack:
        unmatched.add(idx)
    if not unmatched:
        return expr
    out: list[str] = []
    for idx, ch in enumerate(expr):
        if idx in unmatched:
            out.append(f'"{ch}"')
        else:
            out.append(ch)
    return "".join(out)


def latex_math_to_typst(latex_expr: str) -> tuple[str, str | None]:
    """Convert a LaTeX math string into `(typst_math_expr, optional_tag)`."""
    cleaned = latex_expr.strip()
    while (cleaned.startswith("$$") and cleaned.endswith("$$") and len(cleaned) > 4) or (
        cleaned.startswith("$") and cleaned.endswith("$") and len(cleaned) > 2
    ):
        cleaned = cleaned[2:-2].strip() if cleaned.startswith("$$") else cleaned[1:-1].strip()
    tag: str | None = None
    m_tag = re.search(r"\\tag\{([^{}]+)\}", cleaned)
    if m_tag:
        tag = m_tag.group(1).strip()
    typ = _convert_inner(cleaned)
    # Strip dangling `display` keyword without parens (e.g. from `\displaystyle` inside inline math)
    typ = re.sub(r"\bdisplay\b(?!\s*\()", "", typ)
    # Prevent chained `a^b^c` or `a_b_c` syntax errors in Typst math
    typ = re.sub(r"(\^(?:\([^()]*\)|[A-Za-z0-9]))\s*\^", r"\1 \"\"^", typ)
    typ = re.sub(r"(_(?:\([^()]*\)|[A-Za-z0-9]))\s*_", r"\1 \"\"_", typ)
    typ = _balance_typst_delimiters(typ)
    typ = re.sub(r"[ \t]{2,}", " ", typ).strip()
    return typ, tag
