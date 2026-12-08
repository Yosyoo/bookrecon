"""Chinese publisher typographic tables: 号数/点数/级数, leading rules, and standard trim sizes."""

from __future__ import annotations

from ..program import LeadingRule, SizeCode, TrimSpec

PT_PER_MM = 72.0 / 25.4
MM_PER_PT = 25.4 / 72.0
Q_UNIT_PT = 0.25 * PT_PER_MM  # 1 级 (Q) = 0.25 mm ≈ 0.7086614 pt

# ---------------------------------------------------------------------------
# Discrete font sizes used in Chinese publishing
# ---------------------------------------------------------------------------

BODY_SIZE_CODES: list[SizeCode] = [
    # Standard Chinese 号数 (strongest publishing priors)
    SizeCode(name="五号", size_pt=10.5, system="hao", prior_bits=1.2),
    SizeCode(name="小五", size_pt=9.0, system="hao", prior_bits=2.2),
    SizeCode(name="小四", size_pt=12.0, system="hao", prior_bits=2.6),
    SizeCode(name="六号", size_pt=7.5, system="hao", prior_bits=4.2),
    SizeCode(name="四号", size_pt=14.0, system="hao", prior_bits=4.5),
    # Point system (InDesign, XeLaTeX/ctex, Word)
    SizeCode(name="10pt", size_pt=10.0, system="point", prior_bits=1.8),
    SizeCode(name="11pt", size_pt=11.0, system="point", prior_bits=2.6),
    SizeCode(name="9.5pt", size_pt=9.5, system="point", prior_bits=3.0),
    SizeCode(name="8.5pt", size_pt=8.5, system="point", prior_bits=3.8),
    SizeCode(name="8pt", size_pt=8.0, system="point", prior_bits=3.8),
    SizeCode(name="11.5pt", size_pt=11.5, system="point", prior_bits=4.2),
    SizeCode(name="12.5pt", size_pt=12.5, system="point", prior_bits=4.8),
    SizeCode(name="13pt", size_pt=13.0, system="point", prior_bits=4.8),
    # Phototypesetting Q-system (级数制, 1Q = 0.25 mm)
    SizeCode(name="15Q", size_pt=round(15 * Q_UNIT_PT, 4), system="q", prior_bits=4.2),
    SizeCode(name="14Q", size_pt=round(14 * Q_UNIT_PT, 4), system="q", prior_bits=4.4),
    SizeCode(name="13Q", size_pt=round(13 * Q_UNIT_PT, 4), system="q", prior_bits=4.4),
    SizeCode(name="16Q", size_pt=round(16 * Q_UNIT_PT, 4), system="q", prior_bits=4.6),
]

ALL_SIZE_CODES: list[SizeCode] = [
    SizeCode(name="七号", size_pt=5.5, system="hao", prior_bits=4.5),
    SizeCode(name="6pt", size_pt=6.0, system="point", prior_bits=4.5),
    SizeCode(name="小六", size_pt=6.5, system="hao", prior_bits=3.8),
    SizeCode(name="7pt", size_pt=7.0, system="point", prior_bits=3.8),
    SizeCode(name="六号", size_pt=7.5, system="hao", prior_bits=2.5),
    SizeCode(name="8pt", size_pt=8.0, system="point", prior_bits=2.5),
    SizeCode(name="8.5pt", size_pt=8.5, system="point", prior_bits=3.0),
    SizeCode(name="小五", size_pt=9.0, system="hao", prior_bits=1.8),
    SizeCode(name="9.5pt", size_pt=9.5, system="point", prior_bits=2.8),
    SizeCode(name="10pt", size_pt=10.0, system="point", prior_bits=2.0),
    SizeCode(name="五号", size_pt=10.5, system="hao", prior_bits=1.5),
    SizeCode(name="11pt", size_pt=11.0, system="point", prior_bits=2.8),
    SizeCode(name="11.5pt", size_pt=11.5, system="point", prior_bits=4.0),
    SizeCode(name="小四", size_pt=12.0, system="hao", prior_bits=2.5),
    SizeCode(name="13pt", size_pt=13.0, system="point", prior_bits=4.0),
    SizeCode(name="四号", size_pt=14.0, system="hao", prior_bits=3.0),
    SizeCode(name="小三", size_pt=15.0, system="hao", prior_bits=3.5),
    SizeCode(name="三号", size_pt=16.0, system="hao", prior_bits=3.5),
    SizeCode(name="小二", size_pt=18.0, system="hao", prior_bits=4.0),
    SizeCode(name="二号", size_pt=22.0, system="hao", prior_bits=4.5),
    SizeCode(name="12Q", size_pt=round(12 * Q_UNIT_PT, 4), system="q", prior_bits=4.2),
    SizeCode(name="13Q", size_pt=round(13 * Q_UNIT_PT, 4), system="q", prior_bits=4.2),
    SizeCode(name="14Q", size_pt=round(14 * Q_UNIT_PT, 4), system="q", prior_bits=4.2),
    SizeCode(name="15Q", size_pt=round(15 * Q_UNIT_PT, 4), system="q", prior_bits=4.2),
]

# ---------------------------------------------------------------------------
# Discrete body tracking hypotheses: (tracking_em, prior_bits)
# Publisher prose body almost universally uses 0 tracking.
# ---------------------------------------------------------------------------

TRACKING_GRID_EM: list[tuple[float, float]] = [
    (0.0, 0.5),
    (1.0 / 32.0, 4.2),
    (-1.0 / 32.0, 4.5),
    (1.0 / 16.0, 4.8),
    (-1.0 / 16.0, 5.2),
    (1.0 / 8.0, 5.8),
]

# ---------------------------------------------------------------------------
# Standard Chinese book trim sizes (mm)
# ---------------------------------------------------------------------------

TRIM_SIZES_MM: list[TrimSpec] = [
    TrimSpec(name="正度32开", width_mm=130.0, height_mm=184.0, prior_bits=3.0),
    TrimSpec(name="大32开", width_mm=140.0, height_mm=203.0, prior_bits=2.2),
    TrimSpec(name="异32开", width_mm=145.0, height_mm=210.0, prior_bits=2.8),
    TrimSpec(name="A5", width_mm=148.0, height_mm=210.0, prior_bits=2.5),
    TrimSpec(name="小16开(155x230)", width_mm=155.0, height_mm=230.0, prior_bits=3.0),
    TrimSpec(name="异16开(160x220)", width_mm=160.0, height_mm=220.0, prior_bits=2.6),
    TrimSpec(name="异16开(160x230)", width_mm=160.0, height_mm=230.0, prior_bits=2.6),
    TrimSpec(name="异16开(165x235)", width_mm=165.0, height_mm=235.0, prior_bits=2.6),
    TrimSpec(name="异16开(165x240)", width_mm=165.0, height_mm=240.0, prior_bits=2.8),
    TrimSpec(name="正度16开/B5", width_mm=170.0, height_mm=240.0, prior_bits=2.0),
    TrimSpec(name="ISO-B5", width_mm=176.0, height_mm=250.0, prior_bits=3.0),
    TrimSpec(name="大16开", width_mm=185.0, height_mm=260.0, prior_bits=2.0),
    TrimSpec(name="A4", width_mm=210.0, height_mm=297.0, prior_bits=3.2),
]


def leading_rules_for_size(size_pt: float) -> list[LeadingRule]:
    """Generate deduplicated discrete publisher leading rules for a given body font size."""
    raw: list[LeadingRule] = []

    # 1. Proportional Chinese publisher rules: size * (1 + k/8) (FangZheng 半字/5/8字/3/4字行距)
    # Also common TeX/ctex ratios 1.3, 1.4, 1.5, 1.6, 1.75, 1.8
    for k in range(2, 11):
        val = round(size_pt * (1.0 + k / 8.0), 4)
        # Prefer classic 1/2字 (k=4), 5/8字 (k=5), 3/4字 (k=6), 1/4字 (k=2)
        bits = 2.4 if k in (4, 5, 6) else 3.2
        raw.append(
            LeadingRule(
                name=f"{size_pt:g}pt*(1+{k}/8)",
                leading_pt=val,
                kind="ratio_eighth",
                prior_bits=bits,
            )
        )

    # 2. Half-point multiples (InDesign / LaTeX baselineskip) within [1.15x, 2.35x] of size
    lo_half = round(size_pt * 1.15 * 2)
    hi_half = round(size_pt * 2.35 * 2)
    for h in range(lo_half, hi_half + 1):
        val = h * 0.5
        is_int = (h % 2) == 0
        raw.append(
            LeadingRule(
                name=f"{val:g}pt",
                leading_pt=val,
                kind="half_pt",
                prior_bits=2.5 if is_int else 3.0,
            )
        )

    # 3. Quarter-mm Q-system leading (e.g., 22H, 24H, 25H)
    lo_q = round(size_pt * 1.15 / Q_UNIT_PT)
    hi_q = round(size_pt * 2.35 / Q_UNIT_PT)
    for q in range(lo_q, hi_q + 1):
        val = round(q * Q_UNIT_PT, 4)
        raw.append(
            LeadingRule(
                name=f"{q}H",
                leading_pt=val,
                kind="q_quarter_mm",
                prior_bits=4.2,
            )
        )

    # Deduplicate rules within 0.03 pt, keeping lowest prior_bits
    raw.sort(key=lambda r: (r.leading_pt, r.prior_bits))
    dedup: list[LeadingRule] = []
    for r in raw:
        if dedup and abs(r.leading_pt - dedup[-1].leading_pt) < 0.03:
            if r.prior_bits < dedup[-1].prior_bits:
                dedup[-1] = r
        else:
            dedup.append(r)
    return dedup
