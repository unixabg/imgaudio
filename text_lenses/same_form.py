"""same_form.py — lines of one form: a shared opening, then another shared piece further in.

"Blessed are the ... for they ..." is such a form, and so is "Cursed be ... and
all the people shall say, Amen". What stands between the two is each line's own.
"""

from .same_all import shared

RELATION, FRAME = "same", "form"
DESCRIPTION = "a shared opening, and another shared piece after it"
MIN = {"letter": 3, "word": 1}          # each of the two must be at least this long


def read(lines, least, params):
    marks = [[0.0] * len(l) for l in lines]
    none = dict(marks=marks, findings=[])
    if len(lines) < 2:
        return none
    short, head = min(map(len, lines)), 0
    while head < short and len({l[head] for l in lines}) == 1:
        head += 1
    if head < least:
        return none
    rest = [l[head:] for l in lines]
    pieces = shared(rest, least)
    if not pieces:
        return none
    p = tuple(pieces[0])
    for l, r, m in zip(lines, rest, marks):
        at = next(i for i in range(len(r) - len(p) + 1) if tuple(r[i:i + len(p)]) == p) + head
        m[:head] = [1.0] * head
        m[at:at + len(p)] = [1.0] * len(p)
    return dict(marks=marks, findings=[dict(piece=tuple(lines[0][:head]) + (" ... ",) + p,
                                            size=head + len(p), times=len(lines))])
