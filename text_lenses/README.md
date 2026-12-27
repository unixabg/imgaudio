# Text lenses

A **text lens** is a way of reading a text: it marks the letters or words that
take part in one kind of pattern. `text.py` finds the lenses here by itself.

## Naming

A lens is named for what it does, never for what it was hoped to find.

```
unit - relation - frame
```

| part | answers | words so far |
|---|---|---|
| **unit** | what is compared? | `letter`, `word` |
| **relation** | how must it match? | `same` (repeats forward), `mirror` (repeats backward) |
| **frame** | where must it match? | `all` (every line), `pair` (any two places), `head` (every line's start), `tail` (every line's end), `form` (every line's start, and again further in) |

So `letter-same-all` marks the letters that repeat, forward, in every line.

- A file is `relation_frame.py`. The unit isn't in it, because every lens works
  on every unit: `same_all.py` gives both `letter-same-all` and `word-same-all`.
- A new idea takes a new word in one column, not a new kind of name. Add it to
  the vocabulary at the top of `text.py` and to this table.
- Likely next words: unit `idea` (needs a word list by meaning); relation `rare`
  (unlike the rest of the book) and `absent`; frame `whole` (one long
  out-and-back across a passage).

### Nicknames

A nickname is short for one full name. Reports always print the full name.

| nickname | full name | picture |
|---|---|---|
| `origin` | `letter-same-all` | the point every line passes through |
| `weave` | `letter-same-pair` | the threads of the cloth |
| `cross` | `letter-mirror-pair` | the threads that run the other way |
| `acrostic` | `letter-same-head` | an alphabet psalm |
| `refrain` | `word-same-tail` | the line everyone sings back |
| `litany` | `letter-same-form` | a set opening and a set reply |

### The same idea in pictures and video

`origin` is also a lens in `lenses/` and `motion_lenses/`. Only the unit changes:

| tool | full name | the planes | the origin |
|---|---|---|---|
| `text.py` | `letter-same-all` | the lines | the words they all share |
| `imgaudio.py` | `patch-same-all` | the repeats in a picture | what every repeat has |
| `motion.py` | `frame-same-all` | the frames of a video | the scene with nothing happening |

In text it marks what is **shared**. In pictures and video it shows what
**leaves**, because there the shared part is usually the background.

### Composing

| written | means |
|---|---|
| `a,b` | read with each, and report each on its own |
| `a+b` | keep only the letters that **both** mark |

`,` separates lenses, as in `motion.py --motion-lens euler,rhythm`. `+` makes a
new lens out of old ones, and may join units: `word-same-all+cross`. The order
doesn't matter. A composition is written out in full and gets a nickname only
once it has passed the tests below. `scan` reads with one lens at a time.

`+` keeps the letters both lenses mark, so it can't ask for one thing **and**
another. An opening with a reply after it is therefore a lens of its own, `litany`.

## Lenses

| file | marks | shortest piece (letters / words) |
|---|---|---|
| `same_all` | pieces found in every line | 3 / 1 |
| `same_pair` | pieces that occur more than once | 5 / 2 |
| `mirror_pair` | pieces that also occur backward | 5 / 3 |
| `same_head` | the opening all lines share | 1 / 1 |
| `same_tail` | the ending all lines share | 3 / 1 |
| `same_form` | a shared opening, and the longest shared piece after it | 3 / 1, each |

## Before trusting a lens

1. **It finds what is known to be there.** `acrostic` was tried on Psalm 119
   (Westminster Leningrad Codex), whose 22 stanzas of 8 verses each begin with
   one letter of the Hebrew alphabet. It found 22 of 22. In every other run of 8
   verses in the Psalms it found 3 passages, all of verses that begin with
   *vav*, "and". `refrain`, run over all the Psalms four verses at a time, found
   two passages: Psalm 118:1-4 and the whole of Psalm 136, "his steadfast love
   endures forever". `litany`, run over the Hebrew Old Testament eight verses at a
   time, found 11 passages, with Deuteronomy 27:15-26 sharing the most. The others
   are family, travel, and king lists and the laws of Leviticus 18: the form is
   common.
2. **It stays quiet on scrambled text.** `read` compares with 200 scrambles.
   Scrambling is an easy test to beat: any real language repeats itself more than
   that. Compare with other passages too (`scan`).
3. **Say what you expect before you look**, and count a miss as a miss.

The more lenses are tried on one passage, the likelier one shows something by
luck, so say how many you tried. Lenses that agree are not separate witnesses:
they read the same letters.

## What they can't tell you

A lens shows where words return. It doesn't show why, or that a passage matters:
`origin` finds Peter's threefold answer in John 21, and also the mat in John 5.
It misses an idea repeated in other words. Drawing a palindrome always makes a
cross.

## Writing a lens

Copy `_example.py` to `relation_frame.py` and edit it. The contract:

```python
RELATION, FRAME = "same", "tail"
DESCRIPTION = "lines that all end alike"
MIN = {"letter": 1, "word": 1}

def read(lines, least, params):
    # lines: [[unit, ...], ...]   least: shortest piece to report
    # returns dict(marks=[[0..1 per unit] per line],
    #              findings=[dict(piece=tuple, size=int, times=int), ...])
```
