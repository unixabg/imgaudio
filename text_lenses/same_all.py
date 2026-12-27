"""same_all.py — the pieces that every line shares: the origin they all pass through."""

RELATION, FRAME = "same", "all"
DESCRIPTION = "pieces found in every line"
MIN = {"letter": 3, "word": 1}          # shortest piece worth reporting


def shared(lines, least):
    """The pieces of at least `least` units in every line, longest first,
    leaving out any piece that sits inside a longer one."""
    short = min(lines, key=len)
    found = []
    for size in range(len(short), least - 1, -1):
        rest = [{tuple(l[i:i + size]) for i in range(len(l) - size + 1)} for l in lines]
        for piece in sorted(set.intersection(*rest)):
            if not any(piece == big[i:i + size] for big in found
                       for i in range(len(big) - size + 1)):
                found.append(piece)
    return found


def read(lines, least, params):
    marks = [[0.0] * len(l) for l in lines]
    if len(lines) < 2:
        return dict(marks=marks, findings=[])
    pieces = shared(lines, least)
    for l, m in zip(lines, marks):
        for p in pieces:
            for i in range(len(l) - len(p) + 1):
                if tuple(l[i:i + len(p)]) == p:
                    m[i:i + len(p)] = [1.0] * len(p)
    return dict(marks=marks, findings=[dict(piece=p, size=len(p), times=len(lines)) for p in pieces])
