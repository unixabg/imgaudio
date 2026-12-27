"""same_head.py — lines that all begin alike, as in an alphabet psalm."""

RELATION, FRAME = "same", "head"
DESCRIPTION = "the opening that every line has in common"
MIN = {"letter": 1, "word": 1}


def read(lines, least, params):
    size = 0
    if len(lines) > 1:
        while size < min(map(len, lines)) and len({l[size] for l in lines}) == 1:
            size += 1
    if size < least:
        size = 0
    marks = [[1.0] * size + [0.0] * (len(l) - size) for l in lines]
    return dict(marks=marks, findings=[dict(piece=tuple(lines[0][:size]), size=size, times=len(lines))] if size else [])
