#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""ribbon.py - find the repeated trips in a two-witnesses night and show them.

    python3 csi/ribbon.py RUN/links/board_score.csv --boards RUN/boards.csv --out night-out

Reads   board_score.csv (or .csv.gz): host_s,net_us,link,score, about 1 row a second a link
Writes  ribbon.txt   the trips found, with times and match scores
        ribbon.png   each trip as a strip, then all passes laid on one another
        ribbon.wav   the sound of the video (needs imgaudio.py)
        ribbon.mp4   the story video (needs ffmpeg)

How it finds trips: (1) moments when the links stir together more than they would by
chance (each link's night shifted against the others); (2) of those, the largest group
that share one shape, either as they are or played backwards; (3) a pass followed by
its mirror image is a trip out and back.

It says when, and whether it is the same movement again. It does not say who, why, or
where: a path also stirs when someone moves beside it, not only across it.

Needs: numpy scipy pillow opencv-python-headless
"""
import argparse, csv, datetime as dt, gzip, math, os, shutil, subprocess, sys
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

FPS, W, H = 30, 1920, 1080
BG = (20, 12, 10); GOLD = np.array([110, 200, 255.]); WHT = (240, 240, 240); MUT = (165, 160, 155)
FONT = cv2.FONT_HERSHEY_SIMPLEX
HALF = 12        # a pass is compared over +-12 s
SHOW = 20        # and drawn over +-20 s
X0, X1, Y0, STRIP = 300, 1620, 800, 204


# ---------------------------------------------------------------- the night
def load(path):
    if not os.path.exists(path):
        sys.exit(f"{path}: no such file")
    op = gzip.open if path.endswith(".gz") else open
    t, l, s = [], [], []
    with op(path, "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                a, b, c = float(r["host_s"]), r["link"], float(r["score"])
            except (KeyError, TypeError, ValueError):
                continue
            t.append(a); l.append(b); s.append(c)
    if not t:
        sys.exit(f"{path}: no rows with host_s, link, and score")
    t0 = int(min(t)); n = int(max(t)) - t0 + 1; links = sorted(set(l)); at = {k: i for i, k in enumerate(links)}
    G = np.full((len(links), n), np.nan)
    for a, b, c in zip(t, l, s):
        i, j = at[b], int(a) - t0
        if not G[i, j] >= c:
            G[i, j] = c
    if n < 1500:
        sys.exit("less than 25 minutes: too short to tell a trip from chance")
    return links, t0, G


def quiet_units(G):
    """each link in units of its own quiet spread (0 = its usual level)"""
    med = np.nanmedian(G, 1, keepdims=True)
    sd = np.maximum(np.nanpercentile(np.abs(G - med), 68.27, axis=1, keepdims=True), .05)
    return np.where(np.isnan(G), 0, (G - med) / sd)


def corr(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    return float((a * b).sum() / max(1e-9, math.sqrt((a * a).sum() * (b * b).sum())))


def cut(S, c, back, h):
    x = S[:, c - h:c + h + 1]
    return x[:, ::-1] if back else x


def moments(Z, rng):
    """centres (s) of the moments when links stir together more than chance"""
    C = np.clip(Z, -3, 6); N = C.shape[1]
    m = uniform_filter1d(C, 5, axis=1).mean(0)
    top = [uniform_filter1d(np.array([np.roll(z, rng.integers(600, N - 600)) for z in C]), 5, axis=1).mean(0).max()
           for _ in range(200)]
    line = float(np.percentile(top, 99)); ix = np.flatnonzero(m > line)
    out = []
    if len(ix):
        for e in np.split(ix, np.flatnonzero(np.diff(ix) > 8) + 1):
            x = np.arange(max(0, e[0] - 3), min(N, e[-1] + 4)); w = np.clip(m[x], 0, None)
            c = int(round((x * w).sum() / w.sum()))
            if SHOW + 8 <= c < N - SHOW - 8 and (not out or c - out[-1] > 5):
                out.append(c)
    return out, line


def family(S, cand, need):
    """the largest group of moments that share a shape: [(centre, backwards, match)]"""
    lags = range(-8, 9); best = []
    for s in cand:
        A = cut(S, s, False, HALF); g = [(s, False)]
        for c in cand:
            if c != s:
                r, d, b = max((corr(A, cut(S, c + d, b, HALF)), d, b) for d in lags for b in (False, True))
                if r >= need:
                    g.append((c + d, b))
        if len(g) > len(best):
            best = g
    if len(best) < 2:
        return []
    for _ in range(5):                       # settle the timing against the others' average
        for i, (c, b) in enumerate(best):
            oth = np.mean([cut(S, *q, HALF) for j, q in enumerate(best) if j != i], 0)
            d = max(range(-4, 5), key=lambda d: corr(oth, cut(S, c + d, b, HALF)))
            best[i] = (min(max(c + d, SHOW), S.shape[1] - SHOW - 1), b)
    best.sort()
    if best[0][1]:                           # the first pass of the night is called "out"
        best = [(c, not b) for c, b in best]
    keep = []
    for i, (c, b) in enumerate(best):
        oth = np.mean([cut(S, *q, HALF) for j, q in enumerate(best) if j != i], 0)
        r = corr(oth, cut(S, c, b, HALF))
        if r >= need:
            keep.append((c, b, r))
    for q in sorted(keep, key=lambda q: -q[2]):          # one moment, one pass: the best match wins
        if q in keep:
            keep = [p for p in keep if p == q or abs(p[0] - q[0]) > 15]
    return keep if len(keep) > 1 else []


def pair_trips(fam, longest):
    """out + return: the best-matching pairs first, short waits preferred, never one inside another"""
    P = [(a[2] + b[2] - .5 * (b[0] - a[0]) / longest, a, b) for a in fam for b in fam
         if not a[1] and b[1] and 25 < b[0] - a[0] <= longest]
    trips = []
    for _, a, b in sorted(P, reverse=True):
        if all(b[0] < c[0] or a[0] > d[0] for c, d in trips):
            trips.append((a, b))
    return sorted(trips)


# ---------------------------------------------------------------- drawing
def ss(x):
    x = min(1, max(0, x)); return x * x * (3 - 2 * x)


def blank(h=H):
    im = np.empty((h, W, 3), np.uint8); im[:] = BG; return im


def txt(im, s, x, y, sz=1., c=WHT, t=2, a=1., mid=True):
    if a <= .02 or not s:
        return
    if mid:
        x -= cv2.getTextSize(s, FONT, sz, t)[0][0] // 2
    cv2.putText(im, s, (int(x), int(y)), FONT, sz, tuple(int(b + (v - b) * min(1, a)) for v, b in zip(c, BG)), t, cv2.LINE_AA)


def heat(v, w, h):
    v = cv2.resize(np.ascontiguousarray(v, np.float32), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    return np.clip(np.array(BG) + (GOLD - np.array(BG)) * np.minimum(1, v * 1.35)
                   + np.array([140, 50, 0]) * np.clip(v - .6, 0, 1), 0, 255).astype(np.uint8)


def level(x):
    return np.where(x > 1, np.clip(x / 6, 0, 1), 0)


def layout(path, ids):
    """-> positions on screen, landmarks, pixels per foot (None = a diagram, not a map)"""
    if path:
        bd, mk = {}, []
        with open(path, newline="") as fh:
            for r in csv.reader(x for x in fh if x.strip() and not x.startswith("#")):
                try:
                    k, x, y = r[0].strip(), float(r[1]), float(r[2])
                except (IndexError, ValueError):
                    continue
                if k.isdigit():
                    bd[k] = (x, y)
                else:
                    mk.append((k[:1], x, y))
        lack = [i for i in ids if i not in bd]
        if lack:
            sys.exit(f"{path}: no position for board(s) {', '.join(lack)}")
        P = [bd[i] for i in ids] + [m[1:] for m in mk]; xs, ys = zip(*P)
        k = min(1200 / max(max(xs) - min(xs), 1), 450 / max(max(ys) - min(ys), 1))
        mx, my = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        at = lambda x, y: (round(960 + (x - mx) * k), round(405 - (y - my) * k))
        return {i: at(*bd[i]) for i in ids}, [(m[0], at(*m[1:])) for m in mk], k
    n = len(ids)
    return {b: (round(960 - 400 * math.cos(2 * math.pi * i / n)), round(405 - 215 * math.sin(2 * math.pi * i / n)))
            for i, b in enumerate(ids)}, [], None


class Story:
    def __init__(s, clock, links, t0, Z, S, trips, stirs, lay):
        s.clock, s.t0, s.trips, s.stirs, s.lay, s.N = clock, t0, trips, stirs, lay, S.shape[1]
        s.links = links
        und = sorted({tuple(sorted(k.split("-"))) for k in links})
        mean = lambda X, p: np.mean([X[links.index(k)] for k in ("-".join(p), "-".join(p[::-1])) if k in links], 0)
        s.fam = [q for t in trips for q in t]
        R = np.array([np.mean([np.clip(cut(mean(S, p)[None], c, b, SHOW), 0, None)[0] for c, b, _ in s.fam], 0) for p in und])
        x = np.arange(-SHOW, SHOW + 1); order = np.argsort((R ** 2 * x).sum(1) / np.maximum((R ** 2).sum(1), 1e-9))
        s.paths = [und[i] for i in order]; s.P = np.array([mean(S, p) for p in s.paths]); s.PZ = np.array([mean(np.clip(Z, -3, 8), p) for p in s.paths])
        s.none = np.zeros(len(s.paths)); s.passes = [level(cut(s.P, c, b, SHOW)) for c, b, _ in s.fam]; s.mean = np.mean(s.passes, 0)

    def net(s, im, v, a=1., la=1.):
        pos, marks, k = s.lay; g = np.zeros((H // 4, W // 4, 3), np.uint8)
        q = [(pos[p[0]], pos[p[1]]) for p in s.paths]
        for (A, B), x in zip(q, v):
            cv2.line(im, A, B, tuple(int(b + (62 - b) * la * a) for b in BG), 2, cv2.LINE_AA)
            if x > 0:
                cv2.line(g, (A[0] // 4, A[1] // 4), (B[0] // 4, B[1] // 4), tuple(map(float, GOLD * x * .8)), 1 + int(4 * x), cv2.LINE_AA)
        if max(v) > 0:
            g = cv2.add(cv2.GaussianBlur(g, (0, 0), 8), cv2.convertScaleAbs(cv2.GaussianBlur(g, (0, 0), 2.5), alpha=.6))
            cv2.add(im, cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR), im)
            for x, (A, B) in sorted(zip(v, q)):
                if x > 0:
                    cv2.line(im, A, B, tuple(map(float, np.minimum(255, GOLD * (.5 + .5 * x) + np.array([110, 50, 0]) * x))), 2 + int(6 * x), cv2.LINE_AA)
        mix = lambda c: tuple(int(b + (v_ - b) * a) for b, v_ in zip(BG, c))
        for m, p in marks:
            cv2.rectangle(im, (p[0] - 13, p[1] - 13), (p[0] + 13, p[1] + 13), mix((80, 80, 80)), 1, cv2.LINE_AA); txt(im, m, p[0], p[1] + 7, .6, MUT, a=a)
        if k:
            ft = next((f for f in (1, 2, 5, 10, 20, 50) if f * k >= 90), 100); w = int(ft * k)
            cv2.line(im, (1640, 640), (1640 + w, 640), mix(MUT), 2, cv2.LINE_AA); txt(im, f"{ft} ft", 1640 + w // 2, 675, .7, MUT, a=a)
            cv2.arrowedLine(im, (1680, 570), (1680, 510), mix(MUT), 2, cv2.LINE_AA, tipLength=.3); txt(im, "N", 1680, 498, .7, MUT, a=a)
        for n, p in pos.items():
            cv2.circle(im, p, 24, mix((70, 58, 50)), -1, cv2.LINE_AA); cv2.circle(im, p, 24, mix(WHT), 2, cv2.LINE_AA); txt(im, n, p[0], p[1] + 9, .8, a=a)

    def scenes(s):
        N, none = s.N, s.none; fade = lambda i, n, d=12: min(1, (i + 1) / d, (n - i) / d)
        nb = len(s.lay[0]); word = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}.get(nb, str(nb))
        many = {1: "Once", 2: "Twice", 3: "Three times"}.get(len(s.trips), f"{len(s.trips)} times")

        def intro(i, n):
            im = blank(); a = fade(i, n); txt(im, "One recording. " + dt.datetime.fromtimestamp(s.t0, s.clock.tz).strftime("%B %-d, %Y"), W / 2, 470, 1.8, a=a, t=3)
            txt(im, f"{word} small radio boards, listening to each other.", W / 2, 560, 1.1, MUT, a=a * ss((i - 25) / 20)); return im, none

        def explain(i, n):
            im = blank(); a = fade(i, n); v = none.copy()
            if i > 110:
                v[:2] = .9 * np.sin(np.pi * min(1, (i - 110) / 95)) ** 2
            s.net(im, v, a, ss((i - 20) / 25)); txt(im, "Radio runs between every pair of boards." if i < 105 else "When something moves on or near a path, it stirs.", W / 2, 745, 1.25, a=min(fade(i, n), abs(i - 105) / 10))
            txt(im, "Demonstration, not data. " + ("Boards where the layout file puts them." if s.lay[2] else "Diagram, not a map."), W / 2, 1040, .75, MUT, a=a); return im, none

        NN = 450; sm = uniform_filter1d(s.PZ, 9, axis=1); rng = np.random.default_rng(5)
        nl = np.quantile(uniform_filter1d(np.array([rng.permutation(z) for z in s.PZ]), 9, axis=1), .99999, axis=1) * 1.15
        nv = np.zeros((len(none), NN))
        for i in range(NN):
            x = sm[:, i * N // NN:(i + 1) * N // NN + 1].max(1); nv[:, i] = np.maximum(np.where(x > nl, np.clip(x / 4, 0, 1), 0), nv[:, i - 1] * .88 if i else 0)
        nv[nv < .05] = 0; nimg = heat(nv, X1 - X0, STRIP); first = s.trips[0][0][0] * NN // N; turn = max(90, first - 5)
        t_h = [t for t in range(N) if (s.t0 + t) % 3600 == 0]; step = max(1, math.ceil(len(t_h) / 10))

        def night(i, n):
            im = blank(); s.net(im, nv[:, i]); txt(im, s.clock(s.t0 + i * N // NN)[:5], W / 2, 110, 1.9, t=3); x = X0 + (i + 1) * (X1 - X0) // n
            im[Y0:Y0 + STRIP, X0:x] = nimg[:, :x - X0]; cv2.line(im, (x, Y0 - 6), (x, Y0 + STRIP + 6), WHT, 2)
            for t in t_h[::step]:
                txt(im, s.clock(s.t0 + t)[:5], X0 + t * (X1 - X0) / N, Y0 + STRIP + 40, .75, MUT)
            txt(im, "The whole recording in fifteen seconds." if i < turn else f"{many}, the same movement goes out and comes back.", W / 2, 745, 1.25, a=min(fade(i, n), abs(i - turn) / 10)); return im, nv[:, i]

        def trip(k):
            (o, _, _), (b, _, _) = s.trips[k]; a, e = max(0, o - 16), min(N - 1, b + 16); spd = max(8, math.ceil((e - a) / 40)); n = int((e - a) * FPS / spd)
            v = level(s.P[:, a:e + 1]); im0 = heat(v, X1 - X0, STRIP); T = np.arange(e - a + 1)
            ph = [(a, "Still."), (o - 8, "Something moves past."), (o + 9, "It has gone by. We wait.")]
            if s.stirs[k][1] and b - 28 > o + 14:
                ph += [(b - 28, "A small stir, before the return."), (b - 12, "")]
            ph += [(b - 8, "Back again, in reverse order."), (b + 10, "Still again.")]

            def f(i, n):
                t = a + i * spd / FPS; im = blank(); x = np.array([np.interp(t - a, T, r) for r in v]); s.net(im, x)
                txt(im, f"Trip {k + 1} of {len(s.trips)}", W / 2, 70, 1., MUT); txt(im, s.clock(s.t0 + int(t)), W / 2, 125, 1.7, t=3)
                j = max(q for q, (u, _) in enumerate(ph) if t >= u); u = ph[j][0]; z = ph[j + 1][0] if j + 1 < len(ph) else e
                txt(im, ph[j][1], W / 2, 745, 1.25, a=min(1, (t - u) / 1.5 + .05, (z - t) / 1.5)); X = X0 + int((i + 1) / n * (X1 - X0))
                im[Y0:Y0 + STRIP, X0:X] = im0[:, :X - X0]; cv2.line(im, (X, Y0 - 6), (X, Y0 + STRIP + 6), WHT, 2)
                txt(im, "stirs first", 150, Y0 + 30, .8, MUT); txt(im, "stirs last", 150, Y0 + STRIP - 10, .8, MUT); txt(im, f"{spd} times real speed", W / 2, 1050, .75, MUT); return im, x
            return n, f

        rows = min(4, len(s.trips)); gap = 690 // rows; PH = min(150, gap - 65); PW = 560

        def fold(i, n):
            im = blank(); fl = ss((i - 90) / 60); mv = ss((i - 190) / 70)
            for t, a, b in ((f"The trips out, and the trips back.", 0, 85), ("Now run the returns backwards...", 90, 180), ("...and lay them all on top of each other.", 190, 275), ("The ribbon.", 285, n)):
                if a <= i < b:
                    txt(im, t, W / 2, 130, 1.5, a=min(1, (i - a + 1) / 12, (b - i) / 12))
            acc = np.zeros((H, W, 3), np.float32); sh = 2 * rows
            for q in range(sh):
                ret = q % 2; r = q // 2; raw = s.passes[q][:, ::-1] if ret else s.passes[q]; c = 1 - 2 * fl if ret else 1
                cx = 1320 if ret else 600; cy = 200 + gap * r + gap / 2; cx += (W / 2 - cx) * mv; cy += (560 - cy) * mv; sc = 1 + .9 * mv
                w = max(2, int(PW * sc * abs(c))); h = int((PH + (150 - PH) * mv) * sc); g = heat(raw[:, ::-1] if c < 0 else raw, w, h).astype(np.float32) - np.array(BG, np.float32)
                x0, y0 = int(cx - w / 2), int(cy - h / 2); acc[y0:y0 + h, x0:x0 + w] += g * (1 - mv * (sh - 1) / sh)
                txt(im, f"trip {r + 1} " + ("back" if ret else "out"), cx, cy + PH / 2 + 30, .75, MUT, a=1 - ss((i - 185) / 15))
            im = np.clip(im + acc, 0, 255).astype(np.uint8); v = none
            if i >= 285:
                z = (i - 285) / 3.4
                if z < 2 * SHOW:
                    v = np.array([np.interp(z, np.arange(2 * SHOW + 1), r) for r in s.mean]); X = int(W / 2 - PW * .95 + z / (2 * SHOW) * PW * 1.9); cv2.line(im, (X, 405), (X, 715), WHT, 2)
            return im, v

        def end(i, n):
            im = blank(); a = fade(i, n, 15); txt(im, "The radio can say when, and that it was the same movement.", W / 2, 480, 1.35, a=a, t=3)
            txt(im, "It cannot say who, or why.", W / 2, 560, 1.35, a=a * ss((i - 30) / 20), t=3); txt(im, "Recorded by two-witnesses, sounded by imgaudio.", W / 2, 1010, .75, MUT, a=a); return im, none
        return [(110, intro), (220, explain), (NN, night)] + [trip(k) for k in range(len(s.trips))] + [(440, fold), (150, end)]

    def picture(s, out):
        n = len(s.trips); rh = 26 * len(s.paths); im = blank(150 + (n + 1) * (rh + 95) + 30)
        txt(im, f"{n} trip{'s' * (n > 1)}, one ribbon", 170, 65, 1.5, t=3, mid=False); txt(im, "Rows are radio paths, in the order they stir. Brightness is how far above quiet.", 170, 105, .75, MUT, mid=False); y = 175
        def rows(y):
            for j, p in enumerate(s.paths):
                txt(im, "-".join(p), 115, y + j * 26 + 20, .6, MUT)
        for k, ((o, _, ro), (b, _, rb)) in enumerate(s.trips):
            wait = b - o; a, e = max(0, o - 30), min(s.N - 1, b + 30)
            txt(im, f"Trip {k + 1}:  out {s.clock(s.t0 + o)}, back {s.clock(s.t0 + b)}  ({wait} s apart)", 170, y - 12, .8, mid=False); rows(y)
            im[y:y + rh, 170:1870] = heat(level(s.P[:, a:e + 1]), 1700, rh); y += rh + 95
        txt(im, f"The ribbon: all {len(s.fam)} passes averaged, returns run backwards ({2 * SHOW} s)", 170, y - 12, .8, mid=False); rows(y); im[y:y + rh, 170:1870] = heat(s.mean, 1700, rh)
        cv2.imwrite(os.path.join(out, "ribbon.png"), im)


# ---------------------------------------------------------------- run
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("score"); ap.add_argument("--boards", help="the run's boards.csv; without it the boards are drawn as a diagram")
    ap.add_argument("--out", default="ribbon-out"); ap.add_argument("--imgaudio", default=os.environ.get("IMGAUDIO"), help="path to imgaudio.py (or set $IMGAUDIO)")
    ap.add_argument("--match", type=float, default=.55, help="how alike two passes must be, 0-1 (0.55)"); ap.add_argument("--longest", type=int, default=900, help="longest wait between out and back, s (900)")
    ap.add_argument("--max-trips", type=int, default=4, help="show at most this many, best matches first (4)"); ap.add_argument("--tz", help="time zone, if not this computer's"); ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    if a.tz:
        from zoneinfo import ZoneInfo
    tz = ZoneInfo(a.tz) if a.tz else None
    clock = lambda t: dt.datetime.fromtimestamp(t, tz).strftime("%H:%M:%S")
    clock.tz = tz
    if not a.imgaudio:
        here = os.path.dirname(os.path.abspath(__file__))
        a.imgaudio = next((p for p in (os.path.join(os.path.dirname(here), "imgaudio.py"), os.path.join(here, "imgaudio.py"), "imgaudio.py", os.path.expanduser("~/imgaudio/imgaudio.py")) if os.path.exists(p)), None)
    links, t0, G = load(a.score); ids = sorted({b for k in links for b in k.split("-")}, key=int); lay = layout(a.boards, ids)
    Z = quiet_units(G); S = gaussian_filter1d(np.clip(Z, -3, 8), 1.2, axis=1); cand, line = moments(Z, np.random.default_rng(1)); fam = family(S, cand, a.match); trips = pair_trips(fam, a.longest)
    os.makedirs(a.out, exist_ok=True); rep = [f"{os.path.basename(a.score)}: {clock(t0)} to {clock(t0 + G.shape[1] - 1)}, {len(links)} links", f"moments when the links stir together: {len(cand)}"]
    # the stir before a return, against quiet stretches of the same night
    act = uniform_filter1d(np.clip(S, 0, None).mean(0), 3); win = lambda c: float(act[max(0, c - 29):max(1, c - 12)].max()); near = cand + [c for c, _, _ in fam]
    base = np.array([win(c) for c in range(40, S.shape[1]) if all(abs(c - q) > 90 for q in near)])
    if len(trips) > a.max_trips:
        rep.append(f"{len(trips)} trips found; showing the {a.max_trips} best"); trips = sorted(sorted(trips, key=lambda t: -(t[0][2] + t[1][2]))[:a.max_trips])
    stirs = []
    for k, ((o, _, ro), (b, _, rb)) in enumerate(trips):
        rare = 100 * float((base >= win(b)).mean()) if len(base) else 100.; ok = b - o >= 50; stirs.append((rare, ok and rare < 5))
        rep.append(f"trip {k + 1}: out {clock(t0 + o)} (match {ro:.2f})  back {clock(t0 + b)} (match {rb:.2f})  " + (f"stir 12-30 s before the return: {rare:.1f}% of quiet moments are this strong" if ok else "too short to look for a stir"))
    used = {c for t in trips for c, _, _ in t}
    for c, b, r in fam:
        if c not in used:
            rep.append(f"same shape, no partner: {clock(t0 + c)} ({'backwards' if b else 'forwards'}, match {r:.2f})")
    for c in cand:
        if all(abs(c - q[0]) > 15 for q in fam):
            rep.append(f"another movement, not this shape: {clock(t0 + c)}")
    print("\n".join(rep)); open(os.path.join(a.out, "ribbon.txt"), "w").write("\n".join(rep) + "\n")
    if not trips:
        sys.exit("no trip out and back found, so there is no ribbon to draw")
    st = Story(clock, links, t0, Z, S, trips, stirs, lay); st.picture(a.out); print("wrote", os.path.join(a.out, "ribbon.png"))
    if a.no_video:
        return
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found: install it for the video (sudo apt install ffmpeg)")
    snd, parts = [], []; p = lambda n: os.path.join(a.out, n); sc = st.scenes()
    for q, (n, f) in enumerate(sc):
        print(f"\rdrawing scene {q + 1} of {len(sc)} ", end="", flush=True); parts.append(p(f"part{q}.mp4"))
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", parts[-1]], stdin=subprocess.PIPE)
        for i in range(n):
            im, v = f(i, n); ff.stdin.write(im.tobytes()); snd.append(v)
        ff.stdin.close()
        if ff.wait():
            sys.exit("ffmpeg failed")
    print(); wav = None
    if a.imgaudio and os.path.exists(a.imgaudio):
        from PIL import Image
        pic = np.array(snd).T; Image.fromarray((pic[::-1] * 255).astype(np.uint8)).save(p("sound.png")); wav = p("ribbon.wav")
        subprocess.run([sys.executable, a.imgaudio, "--rows", str(pic.shape[0]), "--cols", str(pic.shape[1]), "--col-sec", str(1 / FPS), "--f-lo", "220", "--f-hi", "880", "encode", p("sound.png"), wav], check=True); os.remove(p("sound.png"))
    else:
        print("imgaudio.py not found, so the video is silent (use --imgaudio PATH)")
    open(p("parts.txt"), "w").write("".join(f"file '{os.path.basename(x)}'\n" for x in parts))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", p("parts.txt")] + (["-i", wav, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "160k"] if wav else []) + ["-c:v", "copy", "-movflags", "+faststart", p("ribbon.mp4")], check=True)
    for x in parts + [p("parts.txt")]:
        os.remove(x)
    print("wrote", p("ribbon.mp4"))


if __name__ == "__main__":
    main()
