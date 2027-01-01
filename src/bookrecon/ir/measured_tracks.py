"""Size a user-selected slicing topology against measured boxes and hard capacities."""

import itertools

from .experimental_grid import partition
from .publication import relative_program


def measured_tracks(source, boxes, size, em, padding):
    tree = relative_program(source, set(boxes), measured=True)

    # Infer the union of each subtree's measured ink and the minimum realizable
    # size. An image always keeps both source dimensions, even in a nested grid.
    def bounds(node):
        if isinstance(node, str):
            if node == "_":
                raise ValueError("measured tracks insert whitespace automatically")
            box = boxes[node]
            minimum = [
                box[k + 2] - box[k] + 0.01 if node.startswith("I") else em + 0.01 for k in (0, 1)
            ]
            return box, minimum
        dim = int(node[0] == "y")
        pairs = [bounds(child) for child in node[2]]
        rect = [(min if k < 2 else max)(b[k] for b, _ in pairs) for k in range(4)]
        minimum = [(sum if k == dim else max)(s[k] for _, s in pairs) for k in (0, 1)]
        return rect, minimum

    def place(node, frame):
        if isinstance(node, str):
            # Center on the measured material where possible, clip whitespace
            # before moving any content. Do not snap text lines or glyphs.
            target, minimum = bounds(node)
            fitted = list(target)
            for k in (0, 1):
                span = max(minimum[k], target[k + 2] - target[k])
                span = min(span, frame[k + 2] - frame[k])
                center = (target[k] + target[k + 2]) / 2
                fitted[k] = min(frame[k + 2] - span, max(frame[k], center - span / 2))
                fitted[k + 2] = fitted[k] + span
            return partition({node: fitted}, frame, em / 2, padding=padding)
        axis, _, children = node
        k = int(axis == "y")
        pairs = [bounds(child) for child in children]
        floors = [s[k] for _, s in pairs]
        end = frame[k + 2]
        edges = [frame[k]]
        for i in range(1, len(children)):
            # Project each proposed cut into the interval left by the
            # already allocated prefix and all required suffix capacities.
            center = (pairs[i - 1][0][k + 2] + pairs[i][0][k]) / 2
            edges.append(max(edges[-1] + floors[i - 1], min(center, end - sum(floors[i:]))))
        edges.append(end)
        parts = []
        for i, child in enumerate(children):
            sub = list(frame)
            sub[k], sub[k + 2] = edges[i : i + 2]
            parts.append(place(child, sub))
        return [axis, [b - a for a, b in itertools.pairwise(edges)], parts]

    _, minimum = bounds(tree)
    if any(need > have for need, have in zip(minimum, size, strict=True)):
        raise ValueError(f"grid needs {minimum} pt, page {size}, change topology")
    return place(tree, [0, 0, *size])
