#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""subcarriers.py - see every subcarrier of every link in a two-witnesses run.

    python3 csi/subcarriers.py RUN --from 09:00 --to 09:02:30 --out out/sub

Reads   RUN/links/<link>/csi-*.csv.gz (made when a run ends)
Writes  raw.png        amplitude as recorded: one row per subcarrier, time left to right
        change.png     the same, as distance from each subcarrier's own usual level
        <link>.png     change, plain grey, no labels: ready for imgaudio.py encode;
                       gaps are filled from the columns beside them
        info.txt       packets, subcarriers, and gaps for each link

raw:    each link has its own brightness scale. The radio's automatic gain is still in it, so a
        whole column can brighten at once without anything moving.
change: that gain is taken out first, separately for each block of subcarriers (the radio
        measures them in blocks, split by silent rows, and scales each on its own). Then each
        subcarrier's distance from its median is compared with its own usual jitter, so a weak,
        noisy subcarrier does not look like movement. Usual is black; --full (8) times usual is
        full brightness. Something steady for more than half the window counts as usual, so
        include some stillness.

A link heard only faintly is stored in very small whole numbers. Any change under one step is not
shown, so such a link can look quiet, or flicker between black and full, while someone walks by.

Rows are in the order the board reports them, first at the bottom, which is not always the order
of radio frequency. Rows that are always black carry nothing. Grey columns are gaps with no data.
Needs: numpy opencv-python-headless
"""
import argparse, datetime as dt, glob, gzip, os, re, sys, warnings, zlib
import numpy as np
import cv2

BG, INK, MUT, GAP = (20, 12, 10), (240, 240, 240), (165, 160, 155), (58, 52, 50)
F = cv2.FONT_HERSHEY_SIMPLEX


def read(files, a, b):
    """-> times (s), amplitude [packet, subcarrier], lines that could not be read"""
    t, rows, bad = [], [], 0
    for p in files:
        try:
            with gzip.open(p, "rt", errors="replace") as fh:
                for line in fh:
                    if line[:1] == "#" or not line[:10].isdigit():
                        continue
                    s = int(line[:10])
                    if s < a:
                        continue
                    if s >= b + 5:
                        break
                    q, e = line.find('"['), line.rfind(']"')
                    if q < 0 or e < 0:
                        bad += 1; continue
                    f = line[:q].split(",")
                    try:
                        ns, n = int(f[0]), int(f[23])
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            v = np.fromstring(line[q + 2:e], sep=",", dtype=np.int16)
                    except (ValueError, IndexError):
                        bad += 1; continue
                    if len(v) != n or n % 2:
                        bad += 1; continue
                    if f[24] == "1":
                        v[:4] = 0
                    if a <= ns / 1e9 < b:
                        t.append(ns / 1e9); rows.append(np.hypot(v[0::2].astype(np.float32), v[1::2].astype(np.float32)))
        except (EOFError, OSError, zlib.error):
            pass                                     # a file cut short: keep what was read
    if not rows:
        return np.zeros(0), np.zeros((0, 0), np.float32), bad
    k = np.bincount([len(r) for r in rows]).argmax(); ok = [len(r) == k for r in rows]
    return np.array(t)[ok], np.array([r for r, o in zip(rows, ok) if o]), bad + ok.count(False)


def columns(t, X, a, b, w):
    """average the packets that fall in each column; nan where there are none"""
    c = np.clip(((t - a) / (b - a) * w).astype(int), 0, w - 1); n = np.bincount(c, minlength=w).astype(float)
    S = np.zeros((w, X.shape[1])); np.add.at(S, c, X)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (S / n[:, None]).T


def blocks(live, silent=3):
    """the runs of live subcarriers separated by at least this many silent rows"""
    ix = np.flatnonzero(live)
    return np.split(ix, np.flatnonzero(np.diff(ix) > silent) + 1)


def ramp(v):
    v = np.nan_to_num(v)[..., None]; gold = np.array([110, 200, 255.])
    return np.clip(np.array(BG) + (gold - np.array(BG)) * np.minimum(1, v * 1.35) + np.array([140, 50, 0]) * np.clip(v - .6, 0, 1), 0, 255).astype(np.uint8)


def paint(v, w, h):
    im = ramp(v); im[np.isnan(v).all(0)[None, :].repeat(len(v), 0)] = GAP
    return cv2.resize(im[::-1], (w, h), interpolation=cv2.INTER_NEAREST)


def when(s, day, tz):
    h = [int(x) for x in s.split(":")] + [0, 0]
    return dt.datetime(day.year, day.month, day.day, h[0], h[1], h[2], tzinfo=tz)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run"); ap.add_argument("--from", dest="a", required=True, help="clock time HH:MM[:SS]"); ap.add_argument("--to", dest="b", required=True, help="clock time HH:MM[:SS]")
    ap.add_argument("--links", help="only these, e.g. 2-5,5-2"); ap.add_argument("--out", default="out/subcarriers"); ap.add_argument("--full", type=float, default=8, help="times its usual jitter that is full brightness (8)"); ap.add_argument("--tz", help="time zone, if not this computer's")
    o = ap.parse_args(); tz = None
    if o.full <= 2:
        sys.exit("--full must be more than 2")
    if o.tz:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(o.tz)
    root = os.path.join(os.path.expanduser(o.run), "links"); found = {os.path.basename(d): sorted(glob.glob(os.path.join(d, "csi-*.csv.gz"))) for d in glob.glob(os.path.join(root, "*-*")) if re.fullmatch(r"\d+-\d+", os.path.basename(d))}
    found = {k: v for k, v in found.items() if v}
    if not found:
        sys.exit(f"no link recordings in {root} (they are made when a run ends)")
    want = o.links.split(",") if o.links else list(found)
    if [k for k in want if k not in found]:
        sys.exit(f"no such link: {', '.join(k for k in want if k not in found)} (there are: {', '.join(sorted(found))})")
    want.sort(key=lambda k: (sorted(map(int, k.split("-"))), int(k.split("-")[0])))
    first = min(re.search(r"csi-(\d{8}-\d{2})", p).group(1) for v in found.values() for p in v); start = dt.datetime.strptime(first, "%Y%m%d-%H")
    try:
        A, B = when(o.a, start, tz), when(o.b, start, tz)
    except ValueError:
        sys.exit("give times as HH:MM or HH:MM:SS")
    if A.hour < start.hour:
        A += dt.timedelta(days=1); B += dt.timedelta(days=1)
    if B <= A:
        B += dt.timedelta(days=1)
    a, b = A.timestamp(), B.timestamp()
    if b - a > 3 * 3600:
        sys.exit("more than 3 hours at once needs too much memory: choose a shorter stretch")
    os.makedirs(o.out, exist_ok=True); PW, info, raw, chg = 900, [f"{A:%Y-%m-%d %H:%M:%S} to {B:%H:%M:%S}"], {}, {}
    for k in want:
        hrs = [p for p in found[k] if a - 3600 < dt.datetime.strptime(re.search(r"csi-(\d{8}-\d{2})", p).group(1), "%Y%m%d-%H").replace(tzinfo=tz).timestamp() < b]
        t, X, bad = read(hrs, a, b)
        if len(t) < 20:
            info.append(f"{k}: no data in this stretch"); print(info[-1]); continue
        w = int(min(PW, max(60, len(t) / 2)))        # about two packets or more a column
        live = np.median(X, 0) > 0; R = columns(t, X, a, b, w); lo, hi = np.nanpercentile(R[live], [1, 99]); raw[k] = np.clip((R - lo) / max(hi - lo, 1e-6), 0, 1); raw[k][~live] = np.where(np.isnan(R[~live]), np.nan, 0)
        D = np.zeros_like(X); usual = []
        for B_ in blocks(live):
            Y = X[:, B_] / np.maximum(np.median(X[:, B_], 1, keepdims=True), 1e-6); m = np.median(Y, 0); d = np.abs(Y / np.maximum(m, 1e-6) - 1)
            # amplitudes are whole numbers: a row that sits on one value most of the time would seem to have
            # no jitter at all: allow at least one step
            step = 1 / np.maximum(np.median(X[:, B_], 0), 1e-6)
            j = np.maximum(np.median(d, 0), step); usual.append(100 * float(np.median(j))); D[:, B_] = d / j
        chg[k] = np.clip((columns(t, D, a, b, w) - 1.5) / (o.full - 1.5), 0, 1); gap = np.isnan(R).all(0).mean()
        # for the sound, bridge the gaps: left black, they would be heard (and edges would find them)
        full = np.flatnonzero(~np.isnan(chg[k]).all(0)); z = np.array([np.interp(np.arange(w), full, row[full]) for row in chg[k]])
        cv2.imwrite(os.path.join(o.out, f"{k}.png"), (z[::-1] * 255).astype(np.uint8))
        info.append(f"{k}: {len(t)} packets ({len(t) / (b - a):.0f} a second), {X.shape[1]} subcarriers ({int(live.sum())} carry signal), {100 * gap:.0f}% of columns empty, {bad} bad lines, usual jitter by block {', '.join(f'{u:.1f}%' for u in usual)}"); print(info[-1])
    if not raw:
        sys.exit("nothing to draw: check the times")
    ks = list(raw); H = max(max(len(v) for v in raw.values()), 192); H = H * 2 if H < 200 and len(ks) <= 6 else H
    for name, D, note in (("raw", raw, "Raw amplitude. Each link has its own scale."), ("change", chg, f"Change, in times each subcarrier's own usual jitter. Full brightness = {o.full:g} times.")):
        rows = {}
        for k in ks:
            rows.setdefault(tuple(sorted(k.split("-"), key=int)), []).append(k)
        im = np.empty((120 + len(rows) * (H + 62) + 10, 2 * PW + 120, 3), np.uint8); im[:] = BG
        cv2.putText(im, f"Every subcarrier, {A:%b %-d}, {A:%H:%M:%S} to {B:%H:%M:%S}", (40, 45), F, 1., INK, 2, cv2.LINE_AA); cv2.putText(im, note + " One row = one subcarrier.", (40, 82), F, .65, MUT, 1, cv2.LINE_AA)
        for r, ls in enumerate(rows.values()):
            for c, k in enumerate(ls):
                x, y = 40 + c * (PW + 40), 125 + r * (H + 62); im[y:y + H, x:x + PW] = paint(D[k], PW, H); s, d = k.split("-")
                cv2.putText(im, f"{k}  (board {d} hearing board {s})", (x, y - 8), F, .55, INK, 1, cv2.LINE_AA)
                for q in range(5):
                    s_ = f"{A + (B - A) * q / 4:%H:%M:%S}"; tw = cv2.getTextSize(s_, F, .42, 1)[0][0]; cv2.putText(im, s_, (int(x + q * PW / 4 - tw * q / 4), y + H + 17), F, .42, MUT, 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(o.out, name + ".png"), im); print("wrote", os.path.join(o.out, name + ".png"))
    open(os.path.join(o.out, "info.txt"), "w").write("\n".join(info) + "\n")


if __name__ == "__main__":
    main()
