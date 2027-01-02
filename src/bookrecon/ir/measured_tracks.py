"""Size a user-selected slicing topology against measured boxes and hard capacities."""

import itertools

from .experimental_grid import partition
from .publication import relative_program


def sketch(boxes, size, em):
    """Optional geometric cut order. Contains no stream, style or paragraph labels."""
    if not boxes:
        return None
    try:
        source = partition(boxes, [0, 0, *size], em / 2)
    except ValueError:
        return None

    def unpack(tree, axis):
        if isinstance(tree, list) and tree[0] == axis:
            for child in tree[2]:
                yield from unpack(child, axis)
        else:
            yield tree

    def compact(tree):
        if isinstance(tree, str):
            return "" if tree == "_" else tree
        children = list(unpack(tree, tree[0]))
        if len(children) > 40:
            children = tree[2]
        parts = [s for child in children if (s := compact(child))]
        return parts[0] if len(parts) == 1 else f"{tree[0]}({','.join(parts)})"

    text = compact(source)
    try:
        relative_program(text, set(boxes), measured=True)
    except ValueError:
        return None
    return "auto:" + text


def natural_gaps(node):
    # In measured mode "_" requests the existing free gap. The leaf fit
    # already emits its surrounding blank tracks from measured boundaries.
    if isinstance(node, str):
        if node == "_":
            raise ValueError("empty measured group")
        return node
    parts = [natural_gaps(c) for c in node[2] if c != "_"]
    if not parts:
        raise ValueError("empty measured group")
    return parts[0] if len(parts) == 1 else [node[0], [1] * len(parts), parts]


def measured_tracks(source, boxes, size, em, padding):
    tree = natural_gaps(relative_program(source, set(boxes), measured=True))

    # Infer the union of each subtree's measured ink and the minimum realizable
    # size. An image always keeps both source dimensions, even in a nested grid.
    def bounds(node):
        if isinstance(node, str):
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
