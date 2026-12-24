# csi: pictures and sound from Wi-Fi sensing

These tools read recordings made by
[two-witnesses](https://github.com/unixabg/two-witnesses), a kit of small radio
boards that listen to each other over Wi-Fi. When something moves near them, the
radio paths between the boards stir. **CSI**, channel state information, is the
measurement of each path, split into many narrow slices called **subcarriers**.

| tool | reads | makes |
|---|---|---|
| `ribbon.py` | the boards' own score, once a second | trips that went out and came back, as a picture, a sound, and a video |
| `subcarriers.py` | the raw recording | every subcarrier of every path, as pictures ready to be played |

Run them from the top of the repository, in the usual virtual environment (see
Setup in the main README). `ribbon.py` also needs `ffmpeg` for its video.

A path is named sender first: `2-5` is board 5 hearing board 2, and `5-2` is the
other way round.

## Quick start

```bash
cd ~/imgaudio
source .venv/bin/activate
ls ~/tw-data/runs
R=~/tw-data/runs/2026-01-31_0000

python3 csi/ribbon.py $R/links/board_score.csv --boards $R/boards.csv --out out/ribbon
python3 csi/subcarriers.py $R --from 09:00 --to 09:02 --out out/sub
```

Both need the `links/` folder, which two-witnesses makes when a run ends. If it
isn't there, run `~/tw-kit/after_run.sh $R`.

## ribbon.py: trips out and back

Think of each path as a string. Walk through, and the strings tremble in some
order, like a short tune. Walk back the same way, and the tune plays in reverse.
The ribbon is that tune drawn, with every pass laid on the others.

It writes `ribbon.txt` (times and match scores), `ribbon.png`, `ribbon.wav`, and
`ribbon.mp4`. Each path is a pitch, in the order the paths stir. `--no-video`
stops after the picture.

How it works:

1. **Moments.** Every link's night is shifted against the others 200 times, to
   learn how often links stir together by luck. Only moments beyond that count.
2. **Shape.** Among those, it takes the largest group that share one shape,
   either as they are or played backwards.
3. **Trips.** A pass followed by its mirror image is a trip out and back.
4. **The ribbon.** The returns are run backwards and all passes averaged.

It also reports how unusual the 12-30 seconds before each return were, against
quiet stretches of the same recording.

What it needs:

- **At least 25 minutes**, and mostly still, because it learns "quiet" from the
  recording itself.
- **A way out and a way back**, along the same route. A single lap has no return,
  so "no trip out and back found" is then the right answer.
- **More than 25 seconds, and up to 15 minutes, between the two**
  (`--longest` changes the upper limit).

## subcarriers.py: everything the boards measured

The score boils each path down to one number a second. This draws all of it: one
row per subcarrier, and time from left to right.

| file | what it shows |
|---|---|
| `raw.png` | strength as recorded; mostly each subcarrier's own steady level |
| `change.png` | how far each one moved from its usual level, in times its own jitter |
| `2-5.png`, and so on | the change on one path, unlabelled, ready for `imgaudio.py` |
| `info.txt` | packets a second, subcarriers, and gaps |

Choose a stretch that is mostly still, because "usual" is learned from it. Two to
six minutes around a movement works well.

### Reading change.png

- **Straight, bright bars** across all the rows: every subcarrier moved at once.
  They were seen as someone walked past.
- **Thin, leaning streaks**: some subcarriers respond a moment before others, as
  the reflection from a moving body changes length.
- **Patches on only some rows**: seen with movement off to one side.
- **Only the paths that share one board**: seen with someone close to that board.
- **Grey columns are missing data**, not movement. The pictures for sound bridge
  them, since a lens like `edges` would otherwise find two edges in every gap.
- **A path that is heard faintly can look dark** while someone walks by, or flick
  between black and full brightness. Its strengths are stored as small whole
  numbers, and changes under one step are not shown.

The first four come from one or two examples each, in one place. Treat them as
things to look for, not as rules.

## Playing with the sound

```bash
# one path, plain
python3 imgaudio.py --no-normalize --f-lo 165 --f-hi 3300 encode out/sub/2-5.png out/sub/plain.wav

# half speed
python3 imgaudio.py --no-normalize --f-lo 165 --f-hi 3300 --col-sec 0.1 encode out/sub/2-5.png out/sub/slow.wav

# through a lens
python3 imgaudio.py --no-normalize --f-lo 165 --f-hi 3300 --lens edges encode out/sub/2-5.png out/sub/edges.wav

# on a harp, tuned in base 60
python3 notate.py notes out/sub/plain.wav out/sub/harp.wav \
  --base 60 --scale babylonian_pent --voice harp --voices 4 --grid 16
```

- **Voices:** `harp`, `lyre`, `reed`, `piano`, `vibraphone`, `vibes`, and `pad`.
- **Scales:** `python3 notate.py scales` lists them for both bases.
- **Lenses:** `edges`, `reveal`, and `fractal` keep pitch tied to a subcarrier.
  `spectral` and `phyllotaxis` rearrange the picture, so they are for the ear
  and not for finding things. On a quick walk, `edges` came out busier, not
  clearer; it may suit slower changes.
- **notate.py keeps the strongest notes**, so faint movement can go missing.
- **Trust the pictures over the sound for detail.** Nearly 200 rows are too close
  together at the low end to tell apart, and turning the sound back into a
  picture adds curved fringes, even from a picture where nothing moves.
- **Compare like with like.** Use the same settings for every recording, and
  leave out `--auto-prep`, which can turn a quiet picture inside out.

## What they can't tell you

- **Not who, or why.**
- **Not where, exactly.** A path also stirs when someone moves beside it, not only
  when they cross it. Radio bounces, above all off metal such as a parked car, so
  the straight lines on the map are labels, not beams.
- **Not proof.** `ribbon.py` was tuned on two seven-hour nights from one set of
  four boards. It found three trips in each, and none when a night's links were
  shifted apart. It builds a new shape for every recording, so it is for
  exploring.

To test an idea fairly:

1. Fix the settings, and write down what you expect, before looking.
2. Seal it. `seal.py` in two-witnesses prints a fingerprint that proves later
   what you wrote.
3. Try it on a recording nobody has looked at.
4. Count a miss as a miss.

Moving a board, or a car, changes the radio picture. Note both with each run.

## Privacy

These pictures show when people in a building were up and moving, and
`boards.csv` holds a floor plan. Get the agreement of the people who live there,
and keep the results out of git. `out/` and `ribbon-out/` are already ignored.

## Options

**ribbon.py**

| flag | default | effect |
|---|---|---|
| `--boards` | none | the run's `boards.csv`, to draw the boards to scale; without it, a plain diagram |
| `--out` | ribbon-out | output directory |
| `--no-video` | off | only the times and the picture |
| `--match` | 0.55 | how alike two passes must be, 0-1 |
| `--longest` | 900 | longest wait between out and back, seconds |
| `--max-trips` | 4 | show at most this many, best matches first |
| `--tz` | this computer's | time zone, e.g. `America/Chicago` |
| `--imgaudio` | the one in the folder above | path to `imgaudio.py`; without it the video is silent |

**subcarriers.py**

| flag | default | effect |
|---|---|---|
| `--from` / `--to` | required | clock times, HH:MM or HH:MM:SS; up to 3 hours |
| `--links` | all | only these, e.g. `2-5,5-2` |
| `--out` | out/subcarriers | output directory |
| `--full` | 8 | how many times its usual jitter is full brightness |
| `--tz` | this computer's | time zone, e.g. `America/Chicago` |
