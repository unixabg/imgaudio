#!/usr/bin/env python3
"""
overlay.py — lay recordings over each other, and hear what they share.

Every recording becomes a picture (imgaudio.py's own), the pictures are fitted
to one length without changing any pitch, and laid on top of each other.

  python3 overlay.py one.wav two.wav -o out/both
  python3 overlay.py one.wav two.wav three.wav -o out/all --at pause
  python3 overlay.py one.wav two.wav -o out/both --compare other1.wav other2.wav

Writes, for -o NAME:

  NAME.png            each recording in its own colour, what all share, the tune
  NAME-together.wav   all of them at once
  NAME-shared.wav     only the light that is in every picture, where it falls
  NAME-joined.wav     the same with the dead spots cut out
  NAME-tune.wav       NAME-joined as notes (--midi writes NAME-tune.mid too)
  NAME.txt            how much they share, and whether that is unusual

Any two recordings share something. --compare says how much ordinary ones do:
give it recordings of the same kind (the same voice saying other things, the
same bird on another day) and each is swapped in for each of yours in turn.
"""

import argparse
import contextlib
import io
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import wavfile
from scipy.signal import resample_poly, stft

import imgaudio
import notate

SR = 22050          # every recording is brought to this rate first
COL = 0.016         # seconds a column: fine enough for speech to stay clear
ROWS = 200
COLORS = ["#eb7d23", "#195feb", "#28be50", "#c83cc8", "#c8b41e", "#1eb4be"]


def load(path):
    """A recording at SR, with the silence at its two ends removed."""
    try:
        sr, x = notate.load_audio(path)
    except FileNotFoundError:
        raise SystemExit(f"no such file: {path}")
    except (ValueError, OSError) as e:
        raise SystemExit(f"cannot read {path} as a WAV ({e}). "
                         f"Convert it first: ffmpeg -i {path} converted.wav")
    if sr != SR:
        r = Fraction(SR, sr).limit_denominator(1000)
        x = resample_poly(x, r.numerator, r.denominator)
    peak = np.abs(x).max() if len(x) else 0
    if peak == 0:
        raise SystemExit(f"{path} is silent")
    x = x / peak
    loud = np.flatnonzero(np.abs(x) > 0.02)
    start = loud[0]
    x = x[start:loud[-1] + 1]
    if len(x) < SR // 4:
        raise SystemExit(f"{path} holds less than a quarter second of sound")
    return x, start / SR


def longest_pause(x, least=0.08):
    """(start, end) in seconds of the longest quiet stretch inside x, or None."""
    n = int(0.01 * SR)
    level = np.sqrt((x[:len(x) // n * n].reshape(-1, n) ** 2).mean(1))
    edges = np.flatnonzero(np.diff(np.r_[0, (level < 0.05 * level.max()).astype(int), 0])).reshape(-1, 2)
    edges = [(a, b) for a, b in edges if a > 0 and b < len(level) and (b - a) * 0.01 >= least]
    if not edges:
        return None
    a, b = max(edges, key=lambda e: e[1] - e[0])
    return a * 0.01, b * 0.01


def picture(x, args):
    """imgaudio.py's picture of a sound: rows of pitch (top = high), brightness 0-1."""
    cols = max(8, round(len(x) / SR / COL))
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
        wavfile.write(f"{d}/x.wav", SR, (x * 32000).astype(np.int16))
        imgaudio.decode(f"{d}/x.wav", f"{d}/x.png", sr=SR, rows=ROWS, cols=cols, f_lo=args.f_lo, f_hi=args.f_hi)
        a = np.asarray(Image.open(f"{d}/x.png").convert("L"), dtype=np.float32)
    top = np.percentile(a, 99.5)
    return np.clip(a / (top or 1), 0, 1)


def pitches(x, args):
    """The same picture with four times finer pitch, for reading notes only.

    imgaudio.py's pitch steps are 21.5 Hz, more than a semitone below 360 Hz.
    A longer look tells low notes apart, but blurs quick sounds, so the
    pictures that are measured and played back do not use it.
    """
    cols = max(8, round(len(x) / SR / COL))
    pad = np.pad(x, 1024)
    f, _, z = stft(pad, fs=SR, nperseg=2048, noverlap=2048 - 256, nfft=8192, boundary=None, padded=False)
    hz = imgaudio.freq_grid(args.f_lo, args.f_hi, ROWS)[::-1]
    a = np.abs(z)[[int(np.abs(f - h).argmin()) for h in hz]].astype(np.float32)
    a = np.asarray(Image.fromarray(a).resize((cols, ROWS), Image.BILINEAR))
    a = np.log1p(a * 50)
    return np.clip(a / (np.percentile(a, 99.5) or 1), 0, 1)


def fit(a, marks, widths):
    """Stretch the stretches of a between marks (fractions of its length) to widths."""
    edges = [round(m * a.shape[1]) for m in (0, *marks, 1)]
    parts = []
    for lo, hi, w in zip(edges, edges[1:], widths):
        hi = max(hi, lo + 1)
        lo = min(lo, a.shape[1] - 1)
        parts.append(np.asarray(Image.fromarray(a[:, lo:hi]).resize((w, a.shape[0]), Image.BILINEAR)))
    return np.concatenate(parts, axis=1)


def sound(a, path, args):
    """Play a picture back with imgaudio.py."""
    if a.max() <= 0:
        return False
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
        Image.fromarray((a / a.max() * 255).astype(np.uint8)).save(f"{d}/a.png")
        imgaudio.encode(f"{d}/a.png", str(path), sr=SR, rows=ROWS, cols=a.shape[1], f_lo=args.f_lo,
                        f_hi=args.f_hi, col_sec=COL, gamma=1.0, threshold=0.02)
    return True


def share(pics):
    """0-1: the light in every picture, over the light in any of them."""
    return float(np.min(pics, axis=0).sum() / max(np.max(pics, axis=0).sum(), 1e-9))


def live_columns(a, dead):
    e = np.convolve(a.sum(0), np.ones(3) / 3, "same")
    top = np.percentile(e, 95)
    return e > dead * top if top > 0 else np.zeros(len(e), bool)


def tune(a, args):
    """Notes (start, seconds, Hz, velocity) and where they lie in the picture.

    One step for every --step seconds of a: its brightest pitch, and the next
    brightest too if it is nearly as bright. A pitch that holds is one note.
    """
    hz = imgaudio.freq_grid(args.f_lo, args.f_hi, ROWS)[::-1]
    band = (hz >= args.low) & (hz <= args.high)
    if not band.any():
        raise SystemExit("--low and --high leave no pitches to choose from")
    apart = max(1, round(ROWS / np.log2(args.f_hi / args.f_lo) * 5 / 12))    # five semitones, in rows
    k = max(1, round(args.step / COL))
    root = notate.midi_to_hz(notate.note_name_to_midi(args.root))
    snap = lambda row: notate.snap_to_ratio(hz[row], root, notate.RATIO_SCALES[args.scale])
    steps = []
    for i in range(a.shape[1] // k):
        p = a[:, i * k:(i + 1) * k].mean(1) * band
        row = int(p.argmax())
        if p[row] <= 0:
            steps.append([])
            continue
        q = p.copy()
        q[max(0, row - apart):row + apart + 1] = 0
        two = int(q.argmax())
        steps.append([(snap(r), float(p[r]), r) for r in ([row, two] if q[two] > 0.75 * p[row] else [row])])
    top = max((s[0][1] for s in steps if s), default=0)
    notes, where, i = [], [], 0
    while i < len(steps):
        j = i
        while j + 1 < len(steps) and steps[i] and [s[0] for s in steps[j + 1]] == [s[0] for s in steps[i]]:
            j += 1
        for n, (f, b, row) in enumerate(steps[i]):
            notes.append((i * args.beat, (j - i + 1) * args.beat, f, int((60 + 55 * b / top) * (0.75 if n else 1))))
            where.append((i * k, (j + 1) * k, row))
        i = j + 1
    return notes, where


def draw(path, names, pics, shared, joined, where, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    both = sum((p[..., None] ** 0.75) * np.array(to_rgb(COLORS[i % len(COLORS)])) for i, p in enumerate(pics))
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), facecolor="#12141a", layout="constrained")
    hz = imgaudio.freq_grid(args.f_lo, args.f_hi, ROWS)[::-1]
    ticks = [f for f in (100, 200, 400, 800, 1600, 3200, 6400) if args.f_lo <= f <= args.f_hi]
    grey = lambda a: np.repeat((a / max(a.max(), 1e-9))[..., None] ** 0.75, 3, axis=2)
    dim = grey(joined) * 0.35 if joined.shape[1] else np.zeros((ROWS, 1, 3))
    for ax, im, title in zip(axes, (np.clip(both, 0, 1), grey(shared), dim),
                             ("All of them together", "Only what all of them share",
                              "Dead spots cut out, and the tune")):
        ax.imshow(im, aspect="auto", extent=(0, im.shape[1] * COL, ROWS, 0), interpolation="bilinear")
        ax.set_title(title, color="#f2f0e6", loc="left", fontsize=14)
        ax.set_yticks([int(np.abs(hz - f).argmin()) for f in ticks], [f"{f} Hz" for f in ticks])
        ax.tick_params(colors="#b4b8c4")
    for a, b, row in where:
        axes[2].plot([a * COL + 0.008, b * COL - 0.008], [row, row], color="#f0b64a", lw=4, solid_capstyle="butt")
    axes[2].set_xlabel("seconds", color="#b4b8c4")
    axes[0].legend(handles=[Patch(color=COLORS[i % len(COLORS)], label=n) for i, n in enumerate(names)],
                   loc="upper right", fontsize=9, facecolor="#12141a", labelcolor="#f2f0e6")
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv=None):
    class F(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
        pass
    p = argparse.ArgumentParser(description=__doc__, formatter_class=F)
    p.add_argument("wavs", nargs="+", metavar="WAV", help="two or more recordings")
    p.add_argument("-o", "--output", required=True, metavar="NAME", help="start of the names of the files to write")
    p.add_argument("--at", help='line up one moment: "pause" for the longest pause inside each recording, or '
                   "its time in each, in seconds, such as 2.1,1.3 (default: only the two ends line up)")
    p.add_argument("--as-is", action="store_true", help="do not stretch: start together, keep each one's own time")
    p.add_argument("--compare", nargs="+", default=[], metavar="WAV", help="ordinary recordings of the same kind")
    p.add_argument("--shifts", type=int, default=200, help="times to slide the recordings apart and measure again")
    p.add_argument("--dead", type=float, default=0.18, help="quieter than this part of the loudest is a dead spot")
    g = p.add_argument_group("the tune")
    g.add_argument("--voice", default="lyre", choices=sorted(notate.VOICES), help="notate.py instrument")
    g.add_argument("--scale", default="nid_qablim", choices=sorted(notate.RATIO_SCALES), help="notate.py base-60 scale")
    g.add_argument("--root", default="E3", help="first note of the scale")
    g.add_argument("--step", type=float, default=0.08, help="seconds of shared sound that make one step")
    g.add_argument("--beat", type=float, default=0.25, help="seconds a step lasts in the tune")
    g.add_argument("--low", type=float, default=150, help="lowest pitch to listen for, Hz")
    g.add_argument("--high", type=float, default=1300, help="highest pitch to listen for, Hz")
    g.add_argument("--midi", action="store_true", help="also write NAME-tune.mid")
    p.add_argument("--f-lo", type=float, default=80, help="lowest pitch in the pictures, Hz")
    p.add_argument("--f-hi", type=float, default=6000, help="highest pitch in the pictures, Hz")
    args = p.parse_args(argv)

    if len(args.wavs) < 2:
        p.error("give at least two recordings")
    if args.as_is and args.at:
        p.error("--at stretches the recordings to line them up; it cannot go with --as-is")
    if args.f_hi >= SR / 2:
        p.error(f"--f-hi must be below {SR // 2}")
    if args.step <= 0 or args.beat <= 0:
        p.error("--step and --beat must be above 0")
    try:
        notate.note_name_to_midi(args.root)
    except (ValueError, KeyError):
        p.error(f"--root {args.root} is not a note name; try E3 or F#2")
    base = args.output[:-4] if args.output.lower().endswith((".wav", ".png", ".txt")) else args.output
    out = {k: Path(base + k) for k in (".png", "-together.wav", "-shared.wav", "-joined.wav", "-tune.wav", ".txt")}
    for w in args.wavs + args.compare:
        if Path(w).resolve() in {o.resolve() for o in out.values()}:
            p.error(f"-o {args.output} would write over {w}; choose another name")
    Path(base).parent.mkdir(parents=True, exist_ok=True)

    loaded = [load(w) for w in args.wavs]
    xs = [x for x, _ in loaded]
    secs = [len(x) / SR for x in xs]
    if args.at and args.at != "pause":
        try:
            at = [float(t) for t in args.at.split(",")]
        except ValueError:
            p.error("--at takes the word pause, or one time in seconds for each recording")
        if len(at) != len(xs):
            p.error(f"--at needs {len(xs)} times, one for each recording; it has {len(at)}")
        if args.compare:
            p.error("--compare needs --at pause (or no --at), so that every recording is lined up by the same rule")
        moments = [[t - cut] for t, (_, cut) in zip(at, loaded)]
        for w, m, s in zip(args.wavs, moments, secs):
            if not 0 < m[0] < s:
                p.error(f"the --at time for {w} is outside its sound")
    elif args.at:
        moments = [longest_pause(x) for x in xs]
        for w, m in zip(args.wavs, moments):
            if not m:
                p.error(f"no pause found inside {w}; give the times instead, such as --at 2.1,1.3")
    else:
        moments = [[] for _ in xs]

    # one length for every stretch: the average of the recordings'
    lengths = np.array([np.diff([0, *m, s]) for m, s in zip(moments, secs)])
    widths = [max(1, round(w / COL)) for w in lengths.mean(0)]

    def lay(x, m, see=picture):
        a = see(x, args)
        if args.as_is:
            full = np.zeros((ROWS, max(round(s / COL) for s in secs)), np.float32)
            n = min(full.shape[1], a.shape[1])
            full[:, :n] = a[:, :n]
            return full
        return fit(a, [t / (len(x) / SR) for t in m], widths)

    pics = np.array([lay(x, m) for x, m in zip(xs, moments)])
    shared, together = pics.min(0), pics.max(0)
    live = live_columns(shared, args.dead)
    joined = shared[:, live]
    value = share(pics)

    names = [Path(w).stem for w in args.wavs]
    say = [f"{len(names)} recordings: {', '.join(names)}",
           f"lined up {'at the start only, each in its own time' if args.as_is else 'at both ends' + (' and at the pause' if args.at == 'pause' else ' and at ' + args.at + ' s' if args.at else '')}",
           "", f"They share {value:.1%} of their light."]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if len(names) > 2:
                say.append(f"  {names[i]} and {names[j]}: {share(pics[[i, j]]):.1%}")

    if args.shifts > 0:
        rng = np.random.default_rng(0)
        n = pics.shape[2]
        slid = [share(np.array([pics[0]] + [np.roll(a, rng.integers(n // 10, n - n // 10), axis=1) for a in pics[1:]]))
                for _ in range(args.shifts)]
        say += ["", f"Slid apart {args.shifts} times: {min(slid):.1%} to {max(slid):.1%}, "
                f"and {sum(s >= value for s in slid)} did as well.",
                "  (This tests the timing only. Pausing in the same place is enough to pass it.)"]
    if args.compare:
        others = []
        for w in args.compare:
            x, _ = load(w)
            m = longest_pause(x) if args.at else []
            if args.at and not m:
                print(f"skipped {w}: no pause found inside it", file=sys.stderr)
                continue
            others.append(lay(x, m))
        say += ["", f"With one of yours swapped for each of {len(others)} ordinary recordings:"]
        for i, name in enumerate(names):
            got = [share(np.array([*pics[:i], o, *pics[i + 1:]])) for o in others]
            if got:
                say.append(f"  in place of {name}: {min(got):.1%} to {max(got):.1%}, "
                           f"and {sum(g >= value for g in got)} of {len(got)} did as well")
        if others:
            say.append(f"  By luck alone, yours would come first 1 time in {len(others) + 1} on each line."
                       + (" That is too few to settle anything; about 20 is better." if len(others) < 19 else ""))
    else:
        say += ["", "Not compared with ordinary recordings, so this does not say whether they share",
                "anything special. Any two recordings share something. See --compare."]

    sound(together, out["-together.wav"], args)
    notes, where = [], []
    if live.any() and shared.max() > 0.05:
        sound(shared, out["-shared.wav"], args)
        sound(joined, out["-joined.wav"], args)
        notes, where = tune(np.min([lay(x, m, pitches) for x, m in zip(xs, moments)], axis=0)[:, live], args)
        say += ["", f"Dead spots cut out: {live.sum() * COL:.1f} of {len(live) * COL:.1f} seconds left."]
    if notes:
        y = notate.synthesize(sorted(notes), 60, sr=44100, voice=args.voice)
        wavfile.write(out["-tune.wav"], 44100, (y / max(np.abs(y).max(), 1e-9) * 0.85 * 32767).astype(np.int16))
        if args.midi:
            notate.write_midi(base + "-tune.mid", sorted(notes), 60)
        say += [f"The tune: {args.voice}, {args.scale} from {args.root}, one step for every {args.step} s, "
                f"played at {args.beat} s a step.",
                "  " + " ".join(notate.midi_to_name(round(float(notate.hz_to_midi(n[2])))) for n in sorted(notes))]
    else:
        say += ["", "Nothing is left that all of them share, so there is no shared sound and no tune."]
        for k in ("-shared.wav", "-joined.wav", "-tune.wav"):
            out[k].unlink(missing_ok=True)      # not left over from an earlier run

    draw(out[".png"], names, pics, shared, joined, where, args)
    out[".txt"].write_text("\n".join(say) + "\n", encoding="utf-8")
    print("\n".join(say))
    print("\nwrote " + ", ".join(str(o) for o in out.values() if o.exists())
          + (f", {base}-tune.mid" if args.midi and notes else ""))


if __name__ == "__main__":
    main()
