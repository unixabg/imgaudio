"""mirror_pair.py — pieces that also occur backward: the trip out and the trip back."""

from collections import Counter

from .same_pair import pieces_of

RELATION, FRAME = "mirror", "pair"
DESCRIPTION = "pieces that also occur backward, there or elsewhere"
MIN = {"letter": 5, "word": 3}


def read(lines, least, params):
    marks = [[0.0] * len(l) for l in lines]
    found, size = [], least
    while True:
        runs = pieces_of(lines, size)
        n = Counter(p for p, _, _ in runs)
        back = {p: n[p[::-1]] for p in n if p[::-1] in n}
        if not back and size > least + 1:      # odd and even lengths are separate cases
            break
        for p, k, i in runs:
            if p in back:
                marks[k][i:i + size] = [1.0] * size
        found += [dict(piece=p, size=size, times=n[p], note="reads the same both ways" if p == p[::-1] else
                       f"backward {c} times") for p, c in back.items() if p <= p[::-1]]
        size += 1
    found.sort(key=lambda f: (-f["size"] * f["times"], f["piece"]))
    return dict(marks=marks, findings=found)
