"""
_example.py — template for new text lenses. Copy it to <relation>_<frame>.py
(no leading underscore) and edit. See README.md for the naming convention.
This one is a bare version of same_tail.py.
"""

# Required: the two halves of the name after the unit. Both must be in the
# vocabulary in text.py; to add a word, add it there and to the README table.
RELATION, FRAME = "same", "tail"
DESCRIPTION = "template: lines that all end alike"
MIN = {"letter": 1, "word": 1}      # shortest piece worth reporting, for each unit


def read(lines, least, params):
    """lines:  list of lines, each a list of units (letters or words)
    least:  shortest piece to report (from --least, or MIN)
    params: dict of str -> str from --text-params key=val,key=val
    returns dict(marks=[[0..1 for each unit] for each line],
                 findings=[dict(piece=tuple, size=int, times=int, note=str optional), ...])
    """
    size = 0
    while size < min(map(len, lines)) and len({l[-1 - size] for l in lines}) == 1:
        size += 1
    marks = [[0.0] * (len(l) - size) + [1.0] * size for l in lines]
    return dict(marks=marks, findings=[dict(piece=tuple(lines[0][len(lines[0]) - size:]), size=size,
                                            times=len(lines))] if size >= least else [])
