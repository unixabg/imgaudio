"""
origin.py — what every repeat shares, and what each one has of its own.

Many pictures repeat themselves: bricks, windows, a fence, waves, the lines of
a text drawn as a weave. This lens treats each repeat as a plane and lays them
all through one point. What they share is the origin. What is left is how far
each place stands from it.

How it works:
  1. The picture is slid over itself to find the step, in one or two
     directions, at which it best matches itself (autocorrelation).
  2. Each step is found on one half of the picture and must hold on the other
     half, against every other step tried there. If it doesn't, the picture
     has no shared centre and the lens returns black, which is silence.
  3. Every place is compared with the same place in the repeats around it. The
     median of those is the origin.

In the terms of text_lenses/README.md this is patch-same-all.

Params (via --lens-params):
    show     "own" (default) what differs from the origin;
             "shared" the origin itself, drawn across the picture
    reach    how many repeats to compare with in each direction (3)
    contrast gamma on the "own" picture; above 1 keeps only the strongest (1.0)
"""

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

NAME = "origin"
DESCRIPTION = "what every repeat shares, and what stands apart from it"


def _match(g):
    """how well g matches itself at every step (dy, dx): 1 = exactly, 0 = not"""
    r, c = g.shape
    g = g - gaussian_filter(g, (r / 8, c / 8))       # slow shading is not a repeat
    size = (2 * r, 2 * c)
    def corr(a, b):
        return np.fft.irfft2(np.fft.rfft2(a, size) * np.conj(np.fft.rfft2(b, size)), size)
    one = np.ones_like(g)
    top = corr(g, g)
    e = np.maximum(corr(g * g, one), 1e-9) * np.maximum(corr(one, g * g), 1e-9)
    m = top / np.sqrt(e)
    m[np.maximum(corr(one, one), 0) < .3 * r * c] = 0     # too little overlap to judge
    return np.roll(m, (r, c), (0, 1))                      # step (0, 0) at [r, c]


def _peaks(m, r, c):
    """steps worth trying, best first: local peaks outside the centre blob"""
    s = gaussian_filter(m, .7)
    ring = 1                                               # the centre blob ends where the match first turns up
    row, col = s[r, c:], s[r:, c]
    ends = [next((i for i in range(1, len(v) - 1) if v[i + 1] > v[i] or v[i] < .05), 3) for v in (row, col)]
    ex, ey = max(3, ends[0]), max(3, ends[1])
    top = (s == maximum_filter(s, 5)) & (s > .1)
    ys, xs = np.nonzero(top)
    dy, dx = ys - r, xs - c
    keep = ((dy > 0) | ((dy == 0) & (dx > 0))) & ((np.abs(dx) >= ex) | (np.abs(dy) >= ey))
    order = np.argsort(-s[ys, xs][keep])
    return [(int(a), int(b)) for a, b in zip(dy[keep][order], dx[keep][order])]


def find_steps(g):
    """one or two steps at which the picture repeats, tested on its other half"""
    r, c = g.shape
    halves = (g[:, :c // 2], g[:, c // 2:]) if c >= r else (g[:r // 2], g[r // 2:])
    maps = [_match(h) for h in halves]
    hr, hc = halves[0].shape
    maps[1] = _match(halves[1][:hr, :hc])
    good = []
    whole = _match(g)
    for dy, dx in _peaks(whole, r, c)[:40]:
        if dy >= hr * .6 or abs(dx) >= hc * .6:
            continue
        ok = []
        for m in maps:                                     # each half must agree on its own
            near = m[hr + dy - 1:hr + dy + 2, hc + dx - 1:hc + dx + 2].max()
            ry, rx = int(hr * .6), int(hc * .6)
            rest = m[hr:hr + ry, hc - rx:hc + rx + 1]
            ok.append(near > .2 and near >= np.percentile(rest, 99))
        if all(ok):
            good.append((float(whole[r + dy, c + dx]), dy, dx))
    if not good:
        return []
    best = good[0][0]                                      # of steps that match about as well, the shortest
    short = sorted((f for f in good if f[0] > .8 * best), key=lambda f: np.hypot(f[1] / r, f[2] / c))
    a = short[0]
    for b in short[1:]:                                    # a second one pointing elsewhere
        cross = abs(a[1] * b[2] - a[2] * b[1])
        if cross > .35 * np.hypot(a[1], a[2]) * np.hypot(b[1], b[2]):
            return [a, b]
    return [a]


def origin_of(g, steps, reach=3):
    """for every place, the median of the same place in the repeats around it"""
    r, c = g.shape
    span = range(-reach, reach + 1)
    moves = [(i, j) for i in span for j in (span if len(steps) > 1 else [0]) if (i, j) != (0, 0)]
    stack = []
    for i, j in moves:
        dy = i * steps[0][1] + (j * steps[1][1] if len(steps) > 1 else 0)
        dx = i * steps[0][2] + (j * steps[1][2] if len(steps) > 1 else 0)
        if abs(dy) >= r or abs(dx) >= c:
            continue
        s = np.full((r, c), np.nan, np.float32)
        s[max(0, -dy):r - max(0, dy), max(0, -dx):c - max(0, dx)] = \
            g[max(0, dy):r - max(0, -dy), max(0, dx):c - max(0, -dx)]
        stack.append(s)
    stack = np.array(stack)
    none = np.isnan(stack).all(0)
    stack[:, none] = np.median(g)
    return np.nanmedian(stack, axis=0)


def analyze(grid, params):
    show = params.get("show", "own")
    reach = int(params.get("reach", "3"))
    contrast = float(params.get("contrast", "1.0"))
    g = np.asarray(grid, np.float32)
    steps = find_steps(g) if g.std() > 1e-6 else []
    if not steps:
        print("  origin: no repeat that holds in both halves; nothing shared to compare with")
        return np.zeros_like(g)
    print("  origin: repeats every " + " and every ".join(
        f"{dx} columns, {dy} rows (match {m:.2f})" for m, dy, dx in steps))
    centre = origin_of(g, steps, reach)
    if show == "shared":
        return np.clip(centre, 0, 1).astype(np.float32)
    own = gaussian_filter(np.abs(g - centre), .7)
    floor = np.median(own)                                 # ordinary unevenness between repeats
    own = np.clip(own - floor, 0, None)
    top = np.percentile(own, 99.8)
    return np.clip(own / top if top > 0 else own, 0, 1).astype(np.float32) ** contrast
