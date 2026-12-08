"""Restricted LaTeX math token, brace, and environment validator (no TeX execution)."""

from __future__ import annotations

import re
import unicodedata


class MathValidationError(ValueError):
    """Raised when a math expression contains unsupported or unbalanced LaTeX constructs."""


_MATH_TOKENS = """
frac dfrac tfrac cfrac sqrt left right middle big Big bigg Bigg
bigl bigr Bigl Bigr biggl biggr Biggl Biggr bigm Bigm biggm Biggm
overline underline overbrace underbrace prime not mathscr
hat widehat bar vec overrightarrow overleftarrow dot ddot dddot tilde widetilde breve
check acute grave overset underset stackrel phantom hphantom vphantom smash mathstrut displaystyle
textstyle scriptstyle scriptscriptstyle limits nolimits mathrm mathit mathbf mathsf mathtt mathnormal mathcal
mathbb mathfrak boldsymbol symbf symit symrm symbb symsf symtt symcal symfrak text
textrm textit textbf textnormal operatorname mathop mathbin mathrel mathord mathopen mathclose mathpunct
sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh
coth log ln lg exp lim limsup liminf max min sup inf
arg det dim gcd hom ker Pr mod bmod pmod sum prod
coprod int iint iiint oint bigcup bigcap bigvee bigwedge bigoplus bigotimes alpha
beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa varkappa
lambda mu nu xi omicron pi varpi rho varrho sigma varsigma tau
upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi
Sigma Upsilon Phi Psi Omega infty partial nabla ell hbar imath jmath
Re Im wp aleph beth emptyset varnothing forall exists nexists neg land
lor wedge vee top bot in notin ni subset supset subseteq supseteq
nsubseteq nsupseteq subsetneq supsetneq cup cap setminus smallsetminus uplus sqcup sqcap sqsubseteq
sqsupseteq le leq leqslant ge geq geqslant ne neq approx sim simeq cong equiv
propto ll gg prec succ preceq succeq perp parallel nparallel mid nmid
vdash dashv models bowtie asymp doteq times div cdot ast star circ
bullet pm mp oplus ominus otimes odot oslash to mapsto gets rightarrow
leftarrow leftrightarrow Rightarrow Leftarrow Leftrightarrow longrightarrow longleftarrow longleftrightarrow Longrightarrow Longleftarrow Longleftrightarrow uparrow
downarrow updownarrow Uparrow Downarrow Updownarrow hookrightarrow hookleftarrow rightarrowtail leftarrowtail rightharpoonup rightharpoondown leftharpoonup
leftharpoondown ldots cdots vdots ddots dots dotsc dotsb dotsm dotsi dotso langle
rangle lceil rceil lfloor rfloor vert Vert lvert rvert lVert rVert backslash
colon degree angle triangle square Box diamond clubsuit spadesuit heartsuit diamondsuit quad
qquad enspace thinspace negthinspace substack binom dbinom tbinom begin end symup symnormal
tag notag nonumber xrightarrow xleftarrow boxed
"""
_MATH_COMMANDS = frozenset(_MATH_TOKENS.split())
_MATH_ENVIRONMENTS = frozenset(
    {
        "aligned",
        "alignedat",
        "gathered",
        "matrix",
        "pmatrix",
        "bmatrix",
        "Bmatrix",
        "vmatrix",
        "Vmatrix",
        "cases",
        "smallmatrix",
        "array",
    }
)


def validate_math(source: str) -> str:
    """Validate math tokens, braces, and environments without executing TeX."""
    if not source.strip():
        raise MathValidationError("Empty mathematical expression")
    if any(char in source for char in "$\x00") or "^^" in source:
        raise MathValidationError("Math contains an unsafe TeX delimiter or input escape")
    if any(unicodedata.category(char) == "Cc" and char not in "\n\r\t" for char in source):
        raise MathValidationError("Math contains a control character")
    depth, index = 0, 0
    environment_stack: list[str] = []
    while index < len(source):
        char = source[index]
        if char == "\\":
            index += 1
            if index >= len(source):
                raise MathValidationError("Math ends with an incomplete command")
            if source[index].isalpha() and source[index].isascii():
                match = re.match(r"[A-Za-z]+", source[index:])
                assert match is not None
                command = match.group()
                if command not in _MATH_COMMANDS:
                    raise MathValidationError(f"Unsupported math command: \\{command}")
                index += len(command)
                if command in {"begin", "end"}:
                    match = re.match(r"\s*\{([A-Za-z]+)\}", source[index:])
                    if not match or match.group(1) not in _MATH_ENVIRONMENTS:
                        raise MathValidationError("Unsupported mathematical environment")
                    environment = match.group(1)
                    if command == "begin":
                        environment_stack.append(environment)
                    elif not environment_stack or environment_stack.pop() != environment:
                        raise MathValidationError("Mismatched mathematical environment")
                    index += len(match.group())
                continue
            if source[index] not in r"\,;:! {}|_&%#":
                raise MathValidationError(f"Unsupported math control symbol: \\{source[index]}")
            index += 1
            continue
        if char in "%#":
            raise MathValidationError("Math contains an unescaped TeX comment or parameter character")
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                raise MathValidationError("Unbalanced mathematical braces")
        index += 1
    if depth or environment_stack:
        raise MathValidationError("Unbalanced mathematical braces or environment")
    return source
