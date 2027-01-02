"""Translation-invariant observations of justified paragraphs and multi-paragraph blocks.

Keep aggregate lengths only. No matched source lines or coordinates enter layout.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .imprint import ink


def _extract_bands(gray, pixels_per_pt, expected_pitch):
    """Extract horizontal text bands as (y0, y1, left, right, center, height) in pt."""
    if gray.ndim != 2 or pixels_per_pt <= 0 or expected_pitch <= 0:
        raise ValueError("expected a grayscale paragraph and positive scale")
    scale = float(pixels_per_pt)
    pitch = scale * expected_pitch
    if not 4 <= pitch <= len(gray) / 2.2:
        raise ValueError("insufficient resolution or height")
    pigment, _ = ink(gray)
    support = pigment > 0.25
    # Bridge short gaps in diacritics, preserving interline whitespace.
    rows = support.sum(axis=1)
    if rows.max() < 2:
        raise ValueError("no measurable ink bands")
    active = (rows >= max(2, 0.018 * rows.max())).astype(np.uint8)
    radius = max(1, round(pitch * 0.06))
    active = cv2.morphologyEx(
        active[:, None], cv2.MORPH_CLOSE, np.ones((radius * 2 + 1, 1), np.uint8)
    ).ravel()
    edges = np.flatnonzero(np.diff(np.r_[0, active, 0]))
    bands = []
    for y, end in edges.reshape(-1, 2):
        if end - y < 0.23 * pitch:
            continue
        _, x = np.nonzero(support[y:end])
        if not len(x):
            continue
        bands.append(
            (
                float(y) / scale,
                float(end) / scale,
                float(x.min()) / scale,
                float(x.max() + 1) / scale,
                float(y + end) / (2 * scale),
                float(end - y) / scale,
            )
        )
    return bands


def _ink_mass_area(gray, pixels_per_pt, *, denoise=False):
    """Estimate foreground ink area in pt^2 using dark-tail black point."""
    paper = float(np.percentile(gray, 90))
    black = float(np.percentile(gray, 0.05))
    denom = max(paper - black, 5.0)
    mass = np.clip((paper - gray.astype(np.float32)) / denom, 0.0, 1.0)
    if denoise:
        # Suppress low-level paper speckle on real scans without clipping real strokes.
        mass = np.where(mass >= 0.12, mass, 0.0)
    return float(mass.sum() / (float(pixels_per_pt) ** 2))


@dataclass(frozen=True)
class ParagraphOptics:
    bands: int
    body_width: float
    first_indent: float
    terminal_width: float
    pitch: float
    ink_height: float
    ink_area: float

    def span(self):
        return (self.bands - 1) * self.body_width - self.first_indent + self.terminal_width

    @classmethod
    def measure(cls, gray, pixels_per_pt, expected_pitch):
        if gray.ndim != 2 or pixels_per_pt <= 0 or expected_pitch <= 0:
            raise ValueError("expected a grayscale paragraph and positive scale")
        scale = pixels_per_pt
        pitch = scale * expected_pitch
        if not 4 <= pitch <= len(gray) / 3:
            raise ValueError("insufficient resolution or height")
        bands = _extract_bands(gray, scale, expected_pitch)
        if len(bands) < 4:
            raise ValueError("too few text bands")
        _, _, left, right, centers, heights = np.asarray(bands).T
        gaps = np.diff(centers)
        if np.max(np.abs(gaps / expected_pitch - 1)) > 0.3:
            raise ValueError("irregular pitch")
        middle = right[1:-1] - left[1:-1]
        width = np.median(middle)
        if width < 5 * expected_pitch or np.ptp(middle) > 0.12 * width:
            raise ValueError("not a single justified paragraph")
        order = np.arange(len(centers)) - (len(centers) - 1) / 2
        return cls(
            len(bands),
            float(width),
            float(left[0] - np.median(left[1:])),
            float(right[-1] - left[-1]),
            float(order @ centers / (order @ order)),
            float(np.mean(heights)),
            _ink_mass_area(gray, scale, denoise=False),
        )

    @classmethod
    def measure_block(cls, gray, pixels_per_pt, expected_pitch):
        """Measure single- or multi-paragraph justified text blocks safely.

        Separates isolated first-line indents from multi-line wrap/block shifts,
        handles internal short terminal lines and inter-paragraph gaps, and pools
        stable pitch, measure width, indent offsets, and clean per-paragraph optics.
        """
        bands = _extract_bands(gray, pixels_per_pt, expected_pitch)
        if len(bands) < 3:
            raise ValueError("too few text bands")
        arr = np.asarray(bands)
        y0, y1, left, right, centers, heights = arr.T
        n = len(bands)
        gaps = np.diff(centers)
        regular_mask = np.abs(gaps / expected_pitch - 1.0) <= 0.30
        if not np.any(regular_mask):
            raise ValueError("irregular pitch")
        # Reject non-prose regions with wild vertical irregularity (e.g. scattered labels).
        if np.any(gaps < 0.65 * expected_pitch) or np.any(gaps > 2.4 * expected_pitch):
            raise ValueError("irregular pitch")
        local_pitch = float(np.median(gaps[regular_mask]))

        # Reference left and right edges from the bulk of full-width lines.
        left_ref = float(np.percentile(left, 25))
        right_ref = float(np.percentile(right, 75))
        width_ref = right_ref - left_ref
        if width_ref < 5 * expected_pitch:
            raise ValueError("block narrower than body prose")

        # Identify full-width lines aligned to both margins.
        full_mask = (np.abs(left - left_ref) <= 0.08 * width_ref) & (
            np.abs(right - right_ref) <= 0.08 * width_ref
        )
        # If there are at least 2 full lines, tighten left_ref/right_ref from them.
        if int(full_mask.sum()) >= 2:
            left_ref = float(np.median(left[full_mask]))
            right_ref = float(np.median(right[full_mask]))
            width_ref = right_ref - left_ref

        # Detect multi-line left shifts (e.g., wrap around an inset or block quote)
        # vs isolated single-line paragraph indents.
        indent_thresh = max(0.55 * expected_pitch, 0.03 * width_ref)
        shifted = (left - left_ref > indent_thresh) & (left - left_ref < 0.45 * width_ref)
        wrap_shifted = False
        for k in range(n - 1):
            if shifted[k] and shifted[k + 1] and abs(left[k + 1] - left[k]) <= 0.35 * expected_pitch:
                wrap_shifted = True
                break

        def is_isolated_indent(idx):
            if not shifted[idx]:
                return False
            # An indented first line must be followed by a return to left_ref (unless final band).
            if idx + 1 < n and left[idx + 1] - left_ref > 0.35 * expected_pitch:
                return False
            # Also exclude a centered single line (both left and right inset symmetrically).
            return not (
                (right_ref - right[idx]) > 0.12 * width_ref
                and idx + 1 < n
                and (left[idx + 1] - left_ref) <= 0.35 * expected_pitch
                and abs((left[idx] - left_ref) - (right_ref - right[idx])) < 0.5 * expected_pitch
            )

        # Segment bands into paragraph slices.
        slices = []
        start = 0
        for k in range(n - 1):
            short_tail = (right[k] < right_ref - 0.08 * width_ref) and (
                abs(left[k] - left_ref) <= 0.15 * width_ref or is_isolated_indent(k)
            )
            next_indented = is_isolated_indent(k + 1)
            par_gap = gaps[k] > 1.28 * local_pitch
            if short_tail or next_indented or par_gap:
                slices.append((start, k + 1))
                start = k + 1
        slices.append((start, n))

        scale = float(pixels_per_pt)
        paragraphs = []
        indented_offsets = []
        flush_count = 0
        first_paragraph_indent = None
        slope_pitches = []
        full_widths = []
        total_area = 0.0
        h_img = len(gray)

        for a, b in slices:
            count = b - a
            sub_left = left[a:b]
            sub_right = right[a:b]
            sub_centers = centers[a:b]
            sub_heights = heights[a:b]

            # Classify opening indent for this slice when >= 2 lines establish left margin.
            if count >= 2:
                base_left = float(np.median(sub_left[1:]))
                offset = float(sub_left[0] - base_left)
                is_block_shift = (
                    count >= 2
                    and (sub_left[0] - left_ref > indent_thresh)
                    and (sub_left[1] - left_ref > 0.35 * expected_pitch)
                )
                if not is_block_shift:
                    if first_paragraph_indent is None:
                        first_paragraph_indent = offset
                    if offset >= indent_thresh and offset < 0.45 * width_ref:
                        indented_offsets.append(offset)
                    elif abs(offset) <= 0.35 * expected_pitch:
                        flush_count += 1

            # Build full ParagraphOptics for slices with >= 3 justified lines.
            if count < 3:
                continue
            sub_gaps = np.diff(sub_centers)
            if np.max(np.abs(sub_gaps / expected_pitch - 1.0)) > 0.30:
                continue
            # Interior lines (or lines 0..n-2 if flush-start) define body width.
            interior = sub_right[1:-1] - sub_left[1:-1]
            if len(interior) < 1:
                continue
            p_width = float(np.median(interior))
            if p_width < 5 * expected_pitch:
                continue
            if len(interior) >= 2 and float(np.ptp(interior)) > 0.12 * p_width:
                continue
            # Verify right margin consistency on non-terminal lines.
            if np.max(np.abs(sub_right[:-1] - float(np.median(sub_right[:-1])))) > 0.12 * p_width:
                continue

            order = np.arange(count) - (count - 1) / 2
            p_pitch = float(order @ sub_centers / (order @ order))
            y_top = max(0, int(np.floor((y0[a] - 0.15 * local_pitch) * scale)))
            y_bot = min(h_img, int(np.ceil((y1[b - 1] + 0.15 * local_pitch) * scale)))
            p_area = _ink_mass_area(gray[y_top:y_bot, :], scale, denoise=True)
            total_area += p_area
            slope_pitches.append(p_pitch)
            full_widths.extend(interior.tolist())
            paragraphs.append(
                cls(
                    bands=count,
                    body_width=p_width,
                    first_indent=float(sub_left[0] - float(np.median(sub_left[1:]))),
                    terminal_width=float(sub_right[-1] - sub_left[-1]),
                    pitch=p_pitch,
                    ink_height=float(np.mean(sub_heights)),
                    ink_area=p_area,
                )
            )

        if not paragraphs and int(full_mask.sum()) < 2:
            raise ValueError("no justified paragraph structure")

        pooled_width = float(np.median(full_widths)) if full_widths else float(width_ref)
        pooled_pitch = float(np.median(slope_pitches)) if slope_pitches else local_pitch
        if total_area <= 0:
            total_area = _ink_mass_area(gray, scale, denoise=True)
        return BlockOptics(
            paragraphs=tuple(paragraphs),
            paragraph_count=len(slices),
            body_width=pooled_width,
            pitch=pooled_pitch,
            indented_offsets=tuple(indented_offsets),
            flush_count=flush_count,
            first_paragraph_indent=first_paragraph_indent,
            total_bands=n,
            ink_height=float(np.mean(heights)),
            ink_area=total_area,
            wrap_shifted=wrap_shifted,
            justified_ratio=float(full_mask.sum()) / float(n),
        )

    def advance_delta(self, trial, symbols, em):
        """Infer natural advance from an unjustified tail only near a common break."""
        if self.bands != trial.bands or symbols < 5 or em <= 0:
            return None
        if (
            max(self.terminal_width / self.body_width, trial.terminal_width / trial.body_width)
            > 0.94
        ):
            return None
        difference = self.terminal_width - trial.terminal_width
        if abs(difference) >= em * 0.85:
            return None
        return difference / (symbols - 1)


@dataclass(frozen=True)
class BlockOptics:
    paragraphs: tuple[ParagraphOptics, ...]
    paragraph_count: int
    body_width: float
    pitch: float
    indented_offsets: tuple[float, ...]
    flush_count: int
    first_paragraph_indent: float | None
    total_bands: int
    ink_height: float
    ink_area: float
    wrap_shifted: bool
    justified_ratio: float = 1.0


def diagnose_stream_optics(
    scan_blocks,
    trial_blocks,
    *,
    stream_first,
    stream_style,
    stream_starts,
    first_row_id,
    declared_paragraphs,
    em_pt,
):
    """Diagnose structural choices that prevent continuous typography optimization.

    Returns a list of structured, sample-agnostic diagnostic dicts for the VLM.
    """
    issues = []
    if not scan_blocks or em_pt <= 0:
        return issues

    scan_indents = [
        off for b in scan_blocks if not b.wrap_shifted for off in b.indented_offsets
    ]
    trial_indents = [
        off for b in trial_blocks if b is not None and not b.wrap_shifted for off in b.indented_offsets
    ]

    # 1. Plain style blocks continuous indentation even though scan shows indented starts.
    if stream_style == "plain" and scan_indents and not trial_indents:
        strong = [off for off in scan_indents if off >= 0.75 * em_pt]
        if strong:
            med_pt = round(float(np.median(strong)), 2)
            issues.append(
                {
                    "stream_first": stream_first,
                    "issue": "plain_blocks_indent",
                    "scan_indented_paragraphs": len(strong),
                    "scan_median_indent_pt": med_pt,
                    "scan_median_indent_em": round(med_pt / em_pt, 2),
                    "trial_style": "plain",
                    "action_hint": (
                        "Continuous indent search cannot take effect while style is plain. "
                        "Inspect scan: if paragraphs are indented, refit this stream to "
                        "style='indented' and list only true paragraph-start OCR row IDs in starts "
                        "(omit a mid-sentence opening row ID from starts to keep it flush-left)."
                    ),
                }
            )

    # 2. Indented style over-indents a flush-left continuation opening.
    if (
        stream_style == "indented"
        and first_row_id is not None
        and first_row_id in stream_starts
        and scan_blocks[0].first_paragraph_indent is not None
        and trial_blocks
        and trial_blocks[0] is not None
        and trial_blocks[0].first_paragraph_indent is not None
        and not scan_blocks[0].wrap_shifted
    ):
        s_off = scan_blocks[0].first_paragraph_indent
        t_off = trial_blocks[0].first_paragraph_indent
        if abs(s_off) <= 0.35 * em_pt and t_off >= 0.75 * em_pt:
            issues.append(
                {
                    "stream_first": stream_first,
                    "issue": "opening_over_indented",
                    "scan_opening_indent_pt": round(s_off, 2),
                    "trial_opening_indent_pt": round(t_off, 2),
                    "first_row_id": first_row_id,
                    "action_hint": (
                        "Opening paragraph is flush-left in the scan (likely continuing prior page "
                        "or column) but indented in the trial. Remove the opening OCR row ID from "
                        "starts while keeping style='indented' for subsequent paragraphs."
                    ),
                }
            )

    # 3. Missing paragraph splits (multiple optical paragraphs merged into fewer declared paragraphs).
    # Require justified prose or explicit internal indented openings so ragged-right lists abstain.
    scan_par_total = sum(b.paragraph_count for b in scan_blocks)
    if (
        declared_paragraphs > 0
        and scan_par_total > declared_paragraphs
        and len(scan_blocks) == 1
        and not scan_blocks[0].wrap_shifted
        and (scan_blocks[0].justified_ratio >= 0.50 or len(scan_blocks[0].indented_offsets) >= 2)
    ):
        issues.append(
            {
                "stream_first": stream_first,
                "issue": "fewer_paragraphs_than_scan",
                "scan_optical_paragraphs": scan_par_total,
                "declared_paragraphs": declared_paragraphs,
                "action_hint": (
                    "Scan exhibits more visual paragraph breaks than declared starts. "
                    "Inspect short terminal lines and indented openings in scan and add missing "
                    "paragraph-start OCR row IDs via refit."
                ),
            }
        )

    return issues
