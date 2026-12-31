"""Freeze unlabeled figure crops and synthetic controls before inference."""

import sys
from pathlib import Path

import cv2
import numpy as np

from ..a92.scan import write


def prepare(root, inputs):
    root.mkdir(parents=True, mode=0o700)
    for j, arg in enumerate(inputs):
        p = Path(arg)
        d = root / f"{j:02}"
        d.mkdir()
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(p)
        cv2.imwrite(str(d / "scan.png"), img)
        write(d / "source.json", {"input": str(p)})
    for k, direction in enumerate((1, -1)):
        d = root / f"s{k}"
        d.mkdir()
        img = np.full((240, 480, 3), 255, np.uint8)
        for x, label in ((90, "A"), (390, "B")):
            cv2.circle(img, (x, 120), 51, (17, 17, 17), 3, cv2.LINE_AA)
            cv2.putText(
                img, label, (x - 15, 135), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 2, cv2.LINE_AA
            )
        cv2.arrowedLine(
            img,
            (240 - 90 * direction, 120),
            (240 + 90 * direction, 120),
            (17, 17, 17),
            3,
            cv2.LINE_AA,
            tipLength=0.11,
        )
        cv2.imwrite(str(d / "scan.png"), cv2.GaussianBlur(img, (3, 3), 0.65))
        write(d / "source.json", {"direction": direction, "centers": [90, 390], "radius": 51})


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), sys.argv[2:])
