"""same_pair.py — pieces that come back anywhere: the threads of the weave."""

from collections import Counter

RELATION, FRAME = "same", "pair"
DESCRIPTION = "pieces that occur more than once, in any two places"
MIN = {"letter": 5, "word": 2}


def pieces_of(lines, size):
    """(piece, line, start) for every run of `size` units; runs never cross a line end."""
    return [(tuple(l[i:i + size]), k, i) for k, l in enumerate(lines) for i in range(len(l) - size + 1)]


def read(lines, least, params):
    marks = [[0.0] * len(l) for l in lines]
    found, size = [], least
    while True:
        runs = pieces_of(lines, size)
        n = Counter(p for p, _, _ in runs)
        again = {p: c for p, c in n.items() if c > 1}
        if not again:
            break
        if size == least:
            for p, k, i in runs:
                if p in again:
                    marks[k][i:i + size] = [1.0] * size
        # a shorter piece stays listed only if it occurs more often than the longer one holding it
        found = [f for f in found if not any(c >= f["times"] and any(
            f["piece"] == p[i:i + f["size"]] for i in range(size - f["size"] + 1)) for p, c in again.items())]
        found += [dict(piece=p, size=size, times=c) for p, c in again.items()]
        size += 1
    found.sort(key=lambda f: (-f["size"] * (f["times"] - 1), f["piece"]))
    return dict(marks=marks, findings=found)
