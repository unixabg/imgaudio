#!/usr/bin/env python3
"""
text.py — read a text with a text lens, and hear what the lens found.

  read      one passage, one saying to a line. Writes NAME.txt (what was
            found, and how often scrambled text does as well), NAME.png (letters
            as notes: height = place in the alphabet, bright = found) and
            NAME.wav (each letter a string; found letters loud, the rest soft).

  scan      a whole book: slides a window of --lines lines along it and lists
            the passages where the lens finds something. Nothing to hear.

  get       fetch a passage or a whole book of the Bible in Hebrew or Greek and
            write it in the form the other commands read.

  weave     the text laid against itself, as a picture: every repeat a thread,
            the pieces all lines share in colour. --with puts a second text beside it.

  planes    a web page to turn with a finger: every line a plane, and the pieces
            they share the centre they all pass through. --with adds a second text.

  lenses    list the lenses and their nicknames.

  python3 text.py read beatitudes.txt b.wav                        # letter-same-all, "origin"
  python3 text.py read beatitudes.txt b.wav --text-lens weave,cross   # each on its own
  python3 text.py read beatitudes.txt b.wav --text-lens origin+cross  # only where both agree
  python3 text.py get "Deut 27:15-26" curses.txt
  python3 text.py get Matt matthew.txt
  python3 text.py scan matthew.txt --lines 3 --least 8
  python3 text.py scan matthew.txt --lines 4 --text-lens litany    # an opening and a reply
  python3 text.py weave beatitudes.txt weave.png
  python3 text.py planes beatitudes.txt planes.html

Input is UTF-8 text. A line may start with a label and a tab ("Matt 5:3<TAB>...").
Accents, vowel points, punctuation and case are dropped; Hebrew final letters
count as the ordinary letter.

A lens is named unit-relation-frame. See text_lenses/README.md.
"""

import argparse
import importlib
import sys
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# The vocabulary. A lens name is one word from each, joined by hyphens.
UNITS = {"letter": "single letters", "word": "whole words"}
RELATIONS = {"same": "repeats forward", "mirror": "repeats backward"}
FRAMES = {"all": "in every line", "pair": "in any two places", "head": "at the start of every line",
          "tail": "at the end of every line", "form": "at the start of every line and again further in"}
NICKNAMES = {"origin": "letter-same-all", "weave": "letter-same-pair",
             "cross": "letter-mirror-pair", "acrostic": "letter-same-head",
             "refrain": "word-same-tail", "litany": "letter-same-form"}

ALPHABETS = ["ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ", "אבגדהוזחטיכלמנסעפצקרשת", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
FINALS = str.maketrans("ךםןףץ", "כמנפצ")


# ---------------------------------------------------------------------------
# Lenses and their names
# ---------------------------------------------------------------------------
def load_lenses():
    """relation-frame -> module, for every file in text_lenses/ without a leading _"""
    sys.path.insert(0, str(HERE))
    out = {}
    for path in sorted((HERE / "text_lenses").glob("*.py")):
        if path.name.startswith("_"):
            continue
        mod = importlib.import_module(f"text_lenses.{path.stem}")
        if path.stem != f"{mod.RELATION}_{mod.FRAME}" or mod.RELATION not in RELATIONS or mod.FRAME not in FRAMES:
            sys.exit(f"text_lenses/{path.name}: the file must be named RELATION_FRAME.py, "
                     "with both words in text.py's vocabulary")
        out[f"{mod.RELATION}-{mod.FRAME}"] = mod
    return out


def full_name(name, lenses):
    name = NICKNAMES.get(name.strip(), name.strip())
    unit, _, rest = name.partition("-")
    if unit not in UNITS or rest not in lenses:
        sys.exit(f"unknown text lens '{name}'. Names are unit-relation-frame; try: python3 text.py lenses")
    return unit, rest


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
def plain(body):
    """a string -> its words in plain capital letters"""
    body = unicodedata.normalize("NFD", body.replace("־", " "))
    # marks go before upper(): it would turn a Greek iota subscript into a letter
    body = "".join(c for c in body if not unicodedata.combining(c)).upper().translate(FINALS)
    words = ["".join(c for c in w if c.isalpha()) for w in body.split()]
    return [w for w in words if w]


def load_text(path):
    """[(label, [word, ...]), ...] in plain capital letters"""
    if not Path(path).is_file():
        sys.exit(f"{path}: no such file")
    out = []
    for i, raw in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        label, tab, body = raw.partition("\t")
        if not tab:
            label, body = str(i), raw
        words = plain(body)
        if words and (tab or raw.strip()):
            out.append((label.strip(), words))
    if not out:
        sys.exit(f"{path}: no text found")
    return out


def split_units(words, unit):
    return list("".join(words)) if unit == "letter" else list(words)


def on_letters(marks, words, unit):
    """marks for each unit -> marks for each letter, so lenses of any unit compare"""
    return list(marks) if unit == "letter" else [m for m, w in zip(marks, words) for _ in w]


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def look(text, name, lenses, least=None, params=None):
    """one plain lens: (marks for every letter, findings)"""
    unit, rest = full_name(name, lenses)
    mod = lenses[rest]
    r = mod.read([split_units(w, unit) for w in text], least or mod.MIN[unit], params or {})
    return [np.array(on_letters(m, w, unit), float) for m, w in zip(r["marks"], text)], r["findings"], unit


def compose(text, spec, lenses, least=None, params=None):
    """a+b+c: only the letters that every part marks"""
    parts = [look(text, p, lenses, least, params) for p in spec.split("+")]
    marks = [np.minimum.reduce(ms) for ms in zip(*(p[0] for p in parts))]
    return marks, parts


def share(marks):
    return float(sum(m.sum() for m in marks) / sum(map(len, marks)))


def scramble(text, unit, rng):
    """the same letters (or words) in a random order, line and word lengths kept"""
    pool = [u for w in text for u in split_units(w, unit)]
    pool = [pool[i] for i in rng.permutation(len(pool))]
    out, k = [], 0
    for w in text:
        if unit == "word":
            out.append(pool[k:k + len(w)]); k += len(w)
        else:
            line = []
            for x in w:
                line.append("".join(pool[k:k + len(x)])); k += len(x)
            out.append(line)
    return out


def runs(marks, text):
    """the marked stretches of each line, as text"""
    out = []
    for m, w in zip(marks, text):
        s, cur, got = "".join(w), "", []
        for c, on in zip(s + " ", list(m > .5) + [False]):
            if on:
                cur += c
            elif cur:
                got.append(cur); cur = ""
        out.append(got)
    return out


def report(spec, text, labels, lenses, args, rng):
    marks, parts = compose(text, spec, lenses, args.least, args.params)
    got = share(marks)
    unit = "word" if all(p[2] == "word" for p in parts) else "letter"
    luck = [share(compose(scramble(text, unit, rng), spec, lenses, args.least, args.params)[0])
            for _ in range(args.controls)]
    names = ["-".join(full_name(p, lenses)) for p in spec.split("+")]
    out = [f"[{' + '.join(names)}]", f"marked: {got:.0%} of the letters"]
    if luck:
        as_good = sum(x >= got for x in luck)
        out.append(f"scrambled {unit}s: {np.mean(luck):.1%} on average; {as_good} of {len(luck)} scrambles marked as much"
                   if got else "nothing found")
    if len(parts) == 1:
        sep = "" if parts[0][2] == "letter" else " "
        for f in parts[0][1][:args.show]:
            out.append(f"  {f['size']:3d} {parts[0][2]}s  x{f['times']:<3d} {sep.join(f['piece'])}"
                       + (f"  ({f['note']})" if f.get("note") else ""))
        if len(parts[0][1]) > args.show:
            out.append(f"  ... and {len(parts[0][1]) - args.show} more (--show)")
    else:
        for lab, r in zip(labels, runs(marks, text)):
            out.append(f"  {lab}: {' '.join(r) or '-'}")
    return marks, out


# ---------------------------------------------------------------------------
# Picture and sound
# ---------------------------------------------------------------------------
def alphabet_of(text):
    s = {c for w in text for x in w for c in x}
    for a in ALPHABETS:
        if s <= set(a):
            return a
    return "".join(sorted(s))


def picture(text, marks, alpha, path):
    from PIL import Image
    s = "".join("".join(w) for w in text); m = np.concatenate(marks)
    im = np.zeros((len(alpha) * 8, len(s) * 4), np.uint8)
    for i, (c, on) in enumerate(zip(s, m)):
        y = (len(alpha) - 1 - alpha.index(c)) * 8
        im[y + 2:y + 6, i * 4:i * 4 + 3] = int(60 + 195 * on)
    Image.fromarray(im).save(path)


def sound(text, marks, alpha, args, path):
    import notate
    from scipy.io import wavfile
    ratios = notate.RATIO_SCALES[args.scale]
    root = notate.midi_to_hz(notate.note_name_to_midi(args.root))
    longest = max(len("".join(w)) for w in text)
    notes, at = [], 0.0
    for w, m in zip(text, marks):
        s = "".join(w)
        step = args.note * (longest / len(s) if args.together else 1)
        for i, (c, on) in enumerate(zip(s, m)):
            k = alpha.index(c)
            notes.append((at + i * step, step, root * 2 ** (k // len(ratios)) * ratios[k % len(ratios)], int(28 + 92 * on)))
        if not args.together:
            at += len(s) * step + args.note * 2
    y = notate.synthesize(sorted(notes), 60, sr=44100, voice=args.voice)
    wavfile.write(path, 44100, (np.asarray(y) * 32767).astype(np.int16))


# ---------------------------------------------------------------------------
# Fetching a text
# ---------------------------------------------------------------------------
HEBREW = ("https://raw.githubusercontent.com/openscriptures/morphhb/master/wlc/{}.xml",
          "Gen Exod Lev Num Deut Josh Judg Ruth 1Sam 2Sam 1Kgs 2Kgs 1Chr 2Chr Ezra Neh Esth Job Ps Prov Eccl Song "
          "Isa Jer Lam Ezek Dan Hos Joel Amos Obad Jonah Mic Nah Hab Zeph Hag Zech Mal".split(),
          "Westminster Leningrad Codex, public domain, from the Open Scriptures Hebrew Bible")
GREEK = ("https://raw.githubusercontent.com/LogosBible/SBLGNT/master/data/sblgnt/text/{}.txt",
         "Matt Mark Luke John Acts Rom 1Cor 2Cor Gal Eph Phil Col 1Thess 2Thess 1Tim 2Tim Titus Phlm Heb Jas "
         "1Pet 2Pet 1John 2John 3John Jude Rev".split(),
         "SBL Greek New Testament, copyright 2010 Society of Biblical Literature and Logos Bible Software, CC BY 4.0")


def parse_passage(text):
    """'Deut 27:15-26', 'Matt 5-7', 'Matt 5:1-6:4', 'Ps 119', 'Ruth' -> book, (chapter, verse) from, to"""
    import re
    end = 999
    m = re.fullmatch(r"\s*(\w+)(?:\s+(\d+)(?::(\d+))?(?:\s*[-–]\s*(?:(\d+):)?(\d+))?)?\s*", text)
    if not m:
        sys.exit(f"can't read '{text}'. Try: \"Deut 27:15-26\", \"Matt 5-7\", \"Ps 119\", or \"Ruth\"")
    book, c, v, c2, last = m.groups()
    if not c:
        return book, (0, 0), (end, end)
    c = int(c)
    if v:
        to = (int(c2 or c), int(last or v))
    elif c2:
        to = (int(c2), int(last))
    else:
        to = (int(last or c), end)
    return book, (c, int(v or 0)), to


def cmd_get(args, lenses):
    import urllib.request
    import xml.etree.ElementTree as ET
    book, a, b = parse_passage(args.passage)
    known = {x.lower(): (x, src) for src in (HEBREW, GREEK) for x in src[1]}
    if book.lower() not in known:
        sys.exit(f"unknown book '{book}'. Hebrew: {' '.join(HEBREW[1])}\nGreek: {' '.join(GREEK[1])}")
    book, (url, _, credit) = known[book.lower()]
    try:
        with urllib.request.urlopen(url.format(book), timeout=60) as r:
            raw = r.read().decode("utf-8")
    except OSError as e:
        sys.exit(f"could not fetch {url.format(book)}: {e}")
    rows = []
    if credit is HEBREW[2]:
        ns = "{http://www.bibletechnologies.net/2003/OSIS/namespace}"
        for v in ET.fromstring(raw).iter(ns + "verse"):
            aside = {id(w) for n in v.iter(ns + "note") for w in n.iter(ns + "w")}      # words in the margin
            _, ch, vs = v.get("osisID").split(".")
            rows.append(((int(ch), int(vs)), " ".join("".join(w.itertext()).replace("/", "")
                                                      for w in v.iter(ns + "w") if id(w) not in aside)))
    else:
        for line in raw.splitlines():
            label, tab, body = line.partition("\t")
            if tab:
                ch, vs = label.rsplit(" ", 1)[1].split(":")
                rows.append(((int(ch), int(vs)), "".join(c for c in body if not "⸀" <= c <= "⸅").strip()))
    rows = [(at, body) for at, body in rows if a <= at <= b]
    if not rows:
        sys.exit(f"{args.passage}: no such verses in {book}")
    Path(args.output).write_text("".join(f"{book} {ch}:{vs}\t{body}\n" for (ch, vs), body in rows), encoding="utf-8")
    print(f"wrote {args.output}: {len(rows)} verses\n  {credit}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def panel(path, label, centre, args, lenses):
    import textfigures
    data = load_text(path)
    labels = [d[0] for d in data]; lines = ["".join(d[1]) for d in data]
    if len(lines) < 2:
        sys.exit(f"{path}: a figure needs at least two lines")
    if centre:
        pieces = [["".join(plain(alt)) for alt in piece.split("|")] for piece in centre.split(",")]
        if not all(alt for piece in pieces for alt in piece):
            sys.exit("--center has an empty piece")
        names = [piece.split("|")[0].strip() for piece in centre.split(",")]
        spots = textfigures.given_centre(lines, labels, pieces)
    else:
        names, spots = textfigures.found_centre(lines, lenses["same-all"].shared, args.least or 3)
        print(f"  {path}: the center is {', '.join(names)}")
    return dict(label=label or Path(path).stem, labels=labels, lines=lines, spots=spots, names=names,
                alphabet=alphabet_of([d[1] for d in data]))


def cmd_figure(args, lenses):
    import textfigures
    if not args.other and (args.center_with or args.label_with):
        sys.exit("--center-with and --label-with describe the text given by --with")
    panels = [panel(args.text, args.label, args.center, args, lenses)]
    if args.other:
        panels.append(panel(args.other, args.label_with, args.center_with, args, lenses))
    if args.cmd == "weave":
        if max(sum(map(len, p["lines"])) for p in panels) > 6000:
            sys.exit("too long to weave: keep each text under about 6,000 letters")
        textfigures.weave(panels, args.output, args.thread, args.mirror)
    else:
        textfigures.planes(panels, args.output, args.title or " and ".join(p["label"] for p in panels))
    print(f"wrote {args.output}")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_read(args, lenses):
    data = load_text(args.text); labels = [d[0] for d in data]; text = [d[1] for d in data]
    rng = np.random.default_rng(0)                      # same text -> same report
    out = [f"{Path(args.text).name}: {len(text)} lines, {sum(len(''.join(w)) for w in text)} letters, "
           f"read by text.py --text-lens {args.text_lens}", ""]
    every = []
    for spec in args.text_lens.split(","):
        marks, lines = report(spec, text, labels, lenses, args, rng)
        every.append(marks); out += lines + [""]
    top = [np.maximum.reduce(ms) for ms in zip(*every)]
    base = Path(args.output).with_suffix("")
    alpha = alphabet_of(text)
    picture(text, top, alpha, f"{base}.png"); sound(text, top, alpha, args, f"{base}.wav")
    note = Path(f"{base}.txt")
    if note.exists() and note.resolve() == Path(args.text).resolve():      # never write over the text itself
        note = Path(f"{base}-report.txt")
    note.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out)); print(f"wrote {note}, {base}.png, {base}.wav")


def cmd_scan(args, lenses):
    if "," in args.text_lens or "+" in args.text_lens:
        sys.exit("scan reads with one lens at a time")
    data = load_text(args.text); hits = []; n = max(0, len(data) - args.lines + 1)
    for i in range(0, n, args.step):
        win = data[i:i + args.lines]
        _, found, unit = look([w for _, w in win], args.text_lens, lenses, args.least, args.params)
        if found:
            f = max(found, key=lambda f: f["size"])
            if hits and i <= hits[-1][1] and args.step == 1:       # overlapping windows are one passage
                old = hits[-1]
                hits[-1] = (old[0], i + args.lines - 1, f if f["size"] > old[2]["size"] else old[2])
            else:
                hits.append((i, i + args.lines - 1, f))
    print(f"{Path(args.text).name}: {len(range(0, n, args.step))} windows of {args.lines} lines, {len(hits)} passages")
    sep = "" if full_name(args.text_lens, lenses)[0] == "letter" else " "
    for a, b, f in (sorted(hits, key=lambda h: -h[2]["size"]) if args.step == 1 else hits)[:args.show]:
        print(f"  {data[a][0]} to {data[b][0]}  {f['size']:3d}  {sep.join(f['piece'])}")


def cmd_lenses(args, lenses):
    nick = {v: k for k, v in NICKNAMES.items()}
    for unit in UNITS:
        for rest, mod in lenses.items():
            name = f"{unit}-{rest}"
            print(f"  {name:20s} {nick.get(name, ''):10s} {mod.DESCRIPTION}")


def main(argv=None):
    class F(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
        pass
    p = argparse.ArgumentParser(description=__doc__, formatter_class=F)
    sub = p.add_subparsers(dest="cmd", required=True)
    pairs = lambda s: dict(x.split("=", 1) for x in s.split(",") if "=" in x)
    for cmd in ("read", "scan"):
        q = sub.add_parser(cmd, formatter_class=F)
        q.add_argument("text", help="UTF-8 text, one saying or verse to a line")
        if cmd == "read":
            q.add_argument("output", help="WAV to write; NAME.txt and NAME.png go beside it")
            q.add_argument("--controls", type=int, default=200, help="scrambled copies to compare with")
            q.add_argument("--together", action="store_true", help="play all lines at once, stretched to one length")
            q.add_argument("--voice", default="lyre", help="notate.py instrument")
            q.add_argument("--scale", default="nid_qablim", help="notate.py base-60 scale")
            q.add_argument("--root", default="A2", help="pitch of the first letter of the alphabet")
            q.add_argument("--note", type=float, default=.22, help="seconds a letter")
        else:
            q.add_argument("--lines", type=int, default=3, help="lines in the window")
            q.add_argument("--step", type=int, default=1, help="lines to move the window; same as --lines for stanzas")
        q.add_argument("--text-lens", default="origin", help="a name or nickname; a,b reads with each, a+b keeps what both mark")
        q.add_argument("--least", type=int, default=None, help="shortest piece to report (default: the lens's own)")
        q.add_argument("--text-params", dest="params", type=pairs, default={}, help="key=val,key=val for the lens")
        q.add_argument("--show", type=int, default=12, help="findings to list")
    q = sub.add_parser("get", formatter_class=F)
    q.add_argument("passage", help='such as "Deut 27:15-26", "Matt 5-7", "Ps 119", or a whole book, "Ruth"')
    q.add_argument("output", help="text file to write")
    for cmd in ("weave", "planes"):
        q = sub.add_parser(cmd, formatter_class=F)
        q.add_argument("text", help="UTF-8 text, one saying or verse to a line")
        q.add_argument("output", help="PNG to write" if cmd == "weave" else "HTML page to write")
        q.add_argument("--with", dest="other", metavar="TEXT", help="a second text, in any language")
        q.add_argument("--center", help='the pieces at the center, in order: "piece one,piece two"; a line worded '
                       'differently is covered by "piece|other wording" (default: found with the origin lens)')
        q.add_argument("--center-with", help="the same for the second text")
        q.add_argument("--label", help="name to show (default: the file's)")
        q.add_argument("--label-with", help="the same for the second text")
        q.add_argument("--least", type=int, default=None, help="shortest piece to find for the center (default: 3)")
        if cmd == "weave":
            q.add_argument("--thread", type=int, default=5, help="shortest repeat to draw, in letters")
            q.add_argument("--mirror", action="store_true", help="also draw what repeats backward")
        else:
            q.add_argument("--title", help="heading of the page")
    sub.add_parser("lenses")
    args = p.parse_args(argv)
    {"read": cmd_read, "scan": cmd_scan, "get": cmd_get, "weave": cmd_figure,
     "planes": cmd_figure, "lenses": cmd_lenses}[args.cmd](args, load_lenses())


if __name__ == "__main__":
    main()
