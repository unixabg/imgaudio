"""
origin.py — the picture every frame shares, and each thing that leaves it.

Each frame is treated as a plane, and all of them pass through one point: the
origin, the picture they have in common. Whatever moves leaves that point and
usually comes back. Each separate thing that leaves gets a plane of its own.

  origin    the median of all frames: what is there when nothing happens
  mover     a patch, or patches side by side, that change by more than the
            clip's own noise
  distance  how far a mover stands from the origin, and on which side, along
            the one direction that holds most of its change

Noise is measured from how much each patch jumps from frame to frame, so a
still scene is silent. Changes in the light over the whole picture are fitted,
taken away, and reported. When most of the picture leaves at once, the report
says it is probably the camera.

In the terms of text_lenses/README.md this is frame-same-all.

Params (via --motion-params):
    movers   most movers to report, largest first (6)
    patch    patch size in pixels (8)
    least    how many times the noise a patch must change by (2.5)
"""

import numpy as np
from scipy.ndimage import binary_dilation, label

NAME = "origin"
DESCRIPTION = "what every frame shares, and each thing that leaves it"
UNIT = "of its largest swing"


def _patches(frames, p):
    n, r, c = frames.shape
    r2, c2 = r // p * p, c // p * p
    return frames[:, :r2, :c2].astype(np.float32).reshape(n, r2 // p, p, c2 // p, p).mean((2, 4))


def _words(box):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return f"{['top', 'middle', 'bottom'][min(2, int(y * 3))]} {['left', 'centre', 'right'][min(2, int(x * 3))]}"


def _rate(v, times):
    """a steady rate in turns a second, or None"""
    n = len(v)
    if n < 24:
        return None
    even = np.linspace(times[0], times[-1], n)
    x = np.interp(even, times, v); x = (x - x.mean()) * np.hanning(n)
    f = np.abs(np.fft.rfft(x)) ** 2
    k = int(f[3:].argmax()) + 3
    return float(np.fft.rfftfreq(n, even[1] - even[0])[k]) if f[max(0, k - 1):k + 2].sum() > .5 * f[1:].sum() else None


def _light(x, centre):
    """each frame's brightness against the origin (gain and offset), ignoring what moved"""
    n = len(x); c = centre.ravel(); y = x.reshape(n, -1); fit = np.zeros_like(y)
    for t in range(n):
        ok = np.ones(len(c), bool)
        for _ in range(4):
            g, o = np.polyfit(c[ok], y[t, ok], 1) if np.ptp(c[ok]) > 1 else (1.0, np.median(y[t] - c))
            r = np.abs(y[t] - g * c - o)
            ok = r <= max(1.0, 2.5 * np.median(r))
        fit[t] = g * c + o
    return fit


def read(frames, times, params):
    most = int(params.get("movers", "6"))
    least = float(params.get("least", "2.5"))
    p = max(2, min(int(params.get("patch", "8")), min(frames.shape[1:]) // 4))
    n = len(frames)
    if n < 8:
        return dict(lines=["too few frames to find what they share"], tracks=[], findings=[])
    x = _patches(frames, p)
    shape = x.shape[1:]
    centre = np.median(x, 0)
    fit = _light(x, centre)
    level = fit.mean(1)
    away = x.reshape(n, -1) - fit
    away -= np.median(away, 0)

    jump = np.diff(away, 2, axis=0)                        # frame-to-frame noise, blind to slow movement
    noise = max(.05, float(np.median(np.sqrt((jump ** 2).mean(0) / 6))))
    size = np.sqrt((away ** 2).mean(0)).reshape(shape)
    moved = size > least * noise
    lines = [f"origin: the median of {n} frames"]
    if np.ptp(level) > max(3, 6 * noise):
        lines.append(f"light: the whole picture's brightness moved by {np.ptp(level):.0f} of 255; set aside")

    region, count = label(binary_dilation(moved, np.ones((2, 2))), np.ones((3, 3)))
    region = region * moved
    found = []
    for k in range(1, count + 1):
        on = (region == k).ravel()
        if on.sum() < 2:                                   # one lone patch is not enough to call a thing
            continue
        u, s, vt = np.linalg.svd(away[:, on], full_matrices=False)
        found.append((float((s ** 2).sum()), on, u[:, 0] * s[0] * (1 if vt[0].sum() >= 0 else -1), s[0] ** 2 / (s ** 2).sum()))
    found.sort(key=lambda f: -f[0])
    if not found:
        return dict(lines=lines + ["nothing leaves the origin: no patch changes by more than the clip's noise"],
                    tracks=[], findings=[])
    lines.append(f"movers: {len(found)}" + (f", the largest {most} listed" if len(found) > most else ""))
    tracks, findings, before = [], [], []
    for i, (_, on, v, one) in enumerate(found[:most], 1):
        ys, xs = np.nonzero(on.reshape(shape))
        r, c = shape
        box = (xs.min() / c, ys.min() / r, (xs.max() + 1) / c, (ys.max() + 1) / r)
        rate = _rate(v, times)
        far = np.sqrt((away[:, on] ** 2).sum(1)); far = far / far.max()
        visits = None
        if (far < .3).mean() > .6:                         # mostly home: count the visits, don't look for a rhythm
            rate, visits = None, int((np.diff(np.r_[0, (far > .5).astype(int)]) == 1).sum())
        text = (f"mover {i}: {_words(box)}, x {box[0]:.2f}-{box[2]:.2f}, y {box[1]:.2f}-{box[3]:.2f}; "
                f"farthest from the origin at {times[int(far.argmax())]:.1f} s, near it {(far < .3).mean():.0%} of the time; "
                + (f"left {visits} time{'s' * (visits != 1)}" if visits else
                   f"{rate:.2f} times a second" if rate else "no steady rate"))
        twin = next((k for k, w in before if abs(np.corrcoef(v, w)[0, 1]) > .8), None)
        if twin:
            text += f"; moves together with mover {twin}"
        if on.mean() > .5:
            text += "; most of the picture at once, so probably the camera"
        lines.append(text); before.append((i, v))
        v = v / np.abs(v).max()
        tracks.append(dict(name=f"mover {i}", t=times, value=v, size=float(max(.05, np.percentile(np.abs(v), 90)))))
        findings.append(dict(name=f"mover {i}", box=box, rate=rate))
    return dict(lines=lines, tracks=tracks, findings=findings)
