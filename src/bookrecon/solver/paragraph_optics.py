"""Translation-invariant observations of an isolated, justified paragraph.

Keep aggregate lengths only. No matched source lines or coordinates enter layout.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .imprint import ink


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
        pigment, _ = ink(gray)
        support = pigment > 0.25
        # Bridge short gaps in diacritics, preserving interline whitespace.
        rows = support.sum(axis=1)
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
            bands.append((x.min(), x.max() + 1, (y + end) / 2, end - y))
        if len(bands) < 4:
            raise ValueError("too few text bands")
        left, right, centers, heights = np.asarray(bands).T / scale
        gaps = np.diff(centers)
        if np.max(np.abs(gaps / expected_pitch - 1)) > 0.3:
            raise ValueError("irregular pitch")
        middle = right[1:-1] - left[1:-1]
        width = np.median(middle)
        if width < 5 * expected_pitch or np.ptp(middle) > 0.12 * width:
            raise ValueError("not a single justified paragraph")
        order = np.arange(len(centers)) - (len(centers) - 1) / 2
        # Sparse, anti-aliased text can have very little solid ink. At the
        # 99th percentile the inferred black level then depends on the face.
        # Use the darker tail for area only. Never tune the layout loss here.
        paper = float(np.percentile(gray, 90))
        black = float(np.percentile(gray, 0.05))
        mass = np.clip((paper - gray.astype(np.float32)) / (paper - black), 0, 1)
        return cls(
            len(bands),
            float(width),
            float(left[0] - np.median(left[1:])),
            float(right[-1] - left[-1]),
            float(order @ centers / (order @ order)),
            float(np.mean(heights)),
            float(mass.sum() / scale**2),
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
