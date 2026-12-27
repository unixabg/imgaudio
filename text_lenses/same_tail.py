"""same_tail.py — lines that all end alike: a refrain."""

RELATION, FRAME = "same", "tail"
DESCRIPTION = "the ending that every line has in common"
MIN = {"letter": 3, "word": 1}


def read(lines, least, params):
    size = 0
    while len(lines) > 1 and size < min(map(len, lines)) and len({l[-1 - size] for l in lines}) == 1:
        size += 1
    if size < least:
        size = 0
    marks = [[0.0] * (len(l) - size) + [1.0] * size for l in lines]
    return dict(marks=marks, findings=[dict(piece=tuple(lines[0][len(lines[0]) - size:]), size=size,
                                            times=len(lines))] if size else [])
