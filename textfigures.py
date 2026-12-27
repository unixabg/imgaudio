"""
textfigures.py — the pictures text.py draws: the weave, and planes about a centre.

Both take one text or two. Each text has a centre: the pieces all its lines
share, in order. Two texts need not share a language, only a form, so the first
piece of one is lined up with the first piece of the other, and so on.
"""

import json
import sys
import unicodedata
from pathlib import Path

import numpy as np

COLOURS = ["#f0b64a", "#5fb0e8", "#6cc58f", "#d98bd0"]      # centre pieces, in order
GREY, PINK, GROUND, PANEL = "#4c5264", "#e0708a", "#14161c", "#0d0e12"


# ---------------------------------------------------------------------------
# The centre
# ---------------------------------------------------------------------------
def place(line, pieces, strict_from=0):
    """where each piece (a list of alternatives) sits in a line, in order; None if one is missing"""
    spots, at = [], strict_from
    for alts in pieces:
        hits = [(line.find(a, at), len(a)) for a in alts]
        hits = [h for h in hits if h[0] >= 0]
        if not hits:
            return None
        i, n = min(hits, key=lambda h: (h[0], -h[1]))
        spots.append((i, i + n)); at = i + n
    return spots


def given_centre(lines, labels, pieces):
    out = []
    for s, lab in zip(lines, labels):
        spots = place(s, pieces)
        if spots is None:
            sys.exit(f"line '{lab}' does not hold every center piece, in order. "
                     "Give the other wording after a bar: \"piece one,piece two|other wording\"")
        out.append(spots)
    return out


def found_centre(lines, shared, least):
    """the longest pieces all lines share that keep one order in every line"""
    chosen = []
    for p in ("".join(p) for p in shared([list(s) for s in lines], least)):
        for k in range(len(chosen) + 1):
            trial = chosen[:k] + [p] + chosen[k:]
            if all(place(s, [[q] for q in trial]) for s in lines):
                chosen = trial
                break
    if not chosen:
        sys.exit("these lines share no piece to use as a center. Name one with --center, or lower --least")
    return chosen, [place(s, [[q] for q in chosen]) for s in lines]


# ---------------------------------------------------------------------------
# The weave
# ---------------------------------------------------------------------------
def streaks(s, k, mirror=False):
    """(row, column, length) of every run of k or more letters that recurs"""
    x = np.array([ord(c) for c in s]); y = x[::-1] if mirror else x; n = len(s)
    same = x[:, None] == y[None]
    out = []
    for d in range(-n + 1, n):
        if d == 0 and not mirror:
            continue
        v = np.r_[0, np.diagonal(same, d).astype(np.int8), 0]
        for a, b in zip(np.flatnonzero(np.diff(v) == 1), np.flatnonzero(np.diff(v) == -1)):
            if b - a >= k:
                out.append((a + max(0, -d), a + max(0, d), b - a))
    return out


def weave(panels, path, least=5, mirror=False, size=520):
    """panels: [dict(label, lines, spots, names)], one or two"""
    import matplotlib
    from PIL import Image, ImageDraw, ImageFont, features
    face = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    def text(xy, t, z, fill):
        if any("\u0590" <= c <= "\u05ff" for c in t) and not features.check("raqm"):
            t = "".join(c for c in t if not unicodedata.combining(c))[::-1]      # Pillow alone draws left to right
        d.text(xy, t, font=ImageFont.truetype(str(face), z), fill=fill)
    pad, up = 24, 3
    deep = max(len(p["names"]) for p in panels)
    im = Image.new("RGB", (pad + len(panels) * (size + pad), 70 + size + 24 + 32 * (deep + 1)), GROUND)
    d = ImageDraw.Draw(im)
    for i, p in enumerate(panels):
        s = "".join(p["lines"]); n = len(s); q = size * up / n
        cloth = Image.new("RGB", (size * up, size * up), PANEL); c = ImageDraw.Draw(cloth)
        def thread(a, b, a2, b2, colour, w):
            c.line([(b * q, a * q), (b2 * q, a2 * q)], fill=colour, width=int(w * up))
        thread(0, 0, n, n, GREY, 1.4)
        for a, b, k in streaks(s, least):
            thread(a, b, a + k, b + k, GREY, 2)
        starts = np.cumsum([0] + [len(l) for l in p["lines"]])[:-1]
        for j in range(len(p["names"])):
            runs = [(o + sp[j][0], sp[j][1] - sp[j][0]) for o, sp in zip(starts, p["spots"])]
            for a, la in runs:
                for b, lb in runs:
                    if s[a:a + la] != s[b:b + lb]:         # the same place in the form, but worded otherwise
                        continue
                    thread(a, b, a + la, b + lb, COLOURS[j % len(COLOURS)], 4)
        if mirror:
            for a, b, k in streaks(s, least, True):
                thread(a, n - b, a + k, n - b - k, PINK, 3)
        x = pad + i * (size + pad)
        im.paste(cloth.resize((size, size), Image.LANCZOS), (x, 64))
        text((x, 22), p["label"], 24, "#e6e7ee")
        for j, name in enumerate(p["names"]):
            text((x, 64 + size + 14 + 32 * j), name, 21, COLOURS[j % len(COLOURS)])
    note = "grey: other repeats" + ("    pink: repeats backward" if mirror else "")
    text((pad, 64 + size + 14 + 32 * deep), note, 17, "#969caa")
    im.save(path)


# ---------------------------------------------------------------------------
# Planes about a centre
# ---------------------------------------------------------------------------
def planes(panels, path, title):
    """One web page, nothing to load: every line a plane, the centre pieces on the axis.

    Height is reading order. A centre piece has the same height in every line, so
    that they meet; so does each stretch between, set by its average number of
    letters. A line's own letters stand off the axis by their place in the
    alphabet. A line that ends early has a plane that ends early."""
    k = max(len(p["names"]) for p in panels)
    if any(len(p["names"]) != k for p in panels):
        sys.exit("both texts need the same number of center pieces, so that their forms line up")
    own = lambda s, sp: [s[a:b] for a, b in zip([0] + [e for _, e in sp], [b for b, _ in sp] + [len(s)])]
    gaps = [[own(s, sp) for s, sp in zip(p["lines"], p["spots"])] for p in panels]
    wide = lambda rows: max(np.mean([len(r) for r in g]) for g in rows)
    between = [wide([[l[j] for l in g] for g in gaps]) for j in range(k + 1)]
    pieces = [wide([["x" * (sp[j][1] - sp[j][0]) for sp in p["spots"]] for p in panels]) for j in range(k)]
    at, marks, spans = 0.0, [], []
    for j in range(k + 1):
        spans.append([at, at + between[j]]); at += between[j]
        if j < k:
            marks.append([at, at + pieces[j]]); at += pieces[j]
    norm = lambda rows: [[round(float(a / at), 4), round(float(b / at), 4)] for a, b in rows]
    data = dict(title=title, spans=norm(spans), marks=norm(marks), groups=[])
    for p, g in zip(panels, gaps):
        abc = p["alphabet"]; top = max(1, len(abc) - 1)
        data["groups"].append(dict(label=p["label"], names=p["names"], rows=[dict(
            name=lab, own=[[round(.22 + .78 * abc.index(c) / top, 3) for c in part] for part in l])
            for lab, l in zip(p["labels"], g)]))
    page = PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))
    Path(path).write_text(page, encoding="utf-8")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Planes about a center</title>
<style>
body{margin:0 auto;max-width:640px;padding:16px;background:#14161c;color:#e6e7ee;font:16px/1.5 system-ui,sans-serif}
h1{font-size:20px;font-weight:500;margin:0 0 12px}
canvas{display:block;width:100%;border-radius:12px;background:#0d0e12;touch-action:none;cursor:grab}
.row{display:flex;gap:8px;margin:12px 0;flex-wrap:wrap}
button{flex:1;min-height:44px;border:1px solid #4c5264;border-radius:8px;background:none;color:inherit;font:inherit}
.key{margin:0;padding:0;list-style:none;font-size:14px}
.key i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:8px}
#who{min-height:24px;font-size:14px;color:#b4b9c6}
</style></head><body>
<h1 id="t"></h1>
<canvas id="c" role="img" tabindex="0" aria-label="Planes about one center line; drag or use the arrow keys to turn"></canvas>
<div id="who" aria-live="polite">Drag to turn. Tap a line to name it.</div>
<div class="row"><button id="top">Down the center</button><button id="side">From the side</button><button id="play">Pause</button></div>
<ul class="key" id="key"></ul>
<script>
const D=__DATA__,HUE=["240,182,74","95,176,232"],$=i=>document.getElementById(i);
$('t').textContent=D.title;document.title=D.title;
const add=(colour,text,names)=>{const l=document.createElement('li'),i=document.createElement('i');i.style.background=colour;l.append(i,text);
 (names||[]).forEach((n,k)=>{const b=document.createElement('bdi');b.textContent=n;l.append(k?', then ':'',b)});$('key').append(l)};
D.groups.forEach((g,i)=>add('rgb('+HUE[i]+')',g.label+' ('+g.rows.length+' lines)'));
D.groups.forEach(g=>add('#fff',(D.groups.length>1?'center of '+g.label:'center')+': ',g.names));
const R=Math.min(3,devicePixelRatio||1),W=360,H=460,cv=$('c'),c=cv.getContext('2d');cv.width=W*R;cv.height=H*R;
const P=[],two=D.groups.length>1,last=D.marks.length;
D.groups.forEach((g,gi)=>{const n=g.rows.length;g.rows.forEach((r,i)=>{
 const a=two?(gi*180-80+(n>1?i*160/(n-1):80))*Math.PI/180:i*2*Math.PI/n,S=[];let end=D.marks[last-1][1];
 r.own.forEach((o,k)=>{if(!o.length)return;const[t0,t1]=D.spans[k],L=k?[[0,t0]]:[];
  o.forEach((v,j)=>L.push([v,t0+(j+.7)/(o.length+.4)*(t1-t0)]));if(k<last)L.push([0,t1]);else end=t1;
  const Q=[];for(let j=0;j<L.length-1;j++)for(let t=0;t<5;t++){const f=(1-Math.cos(t/5*Math.PI))/2;Q.push([L[j][0]+(L[j+1][0]-L[j][0])*f,L[j][1]+(L[j+1][1]-L[j][1])*t/5])}
  Q.push(L[L.length-1]);S.push(Q)});
 P.push({a,S,end,hue:HUE[gi],name:g.label+': '+r.name})})});
let ry=.25,rx=.35,to=null,drag=null,moved=0,was=0,pick=null;
let play=!matchMedia('(prefers-reduced-motion: reduce)').matches,run=false;
function pr(r,a,t){const x=r*Math.cos(a+ry),z=r*Math.sin(a+ry),y=(t-.5)*2.6,e=Math.cos(rx),f=Math.sin(rx),v=y*e+z*f,w=z*e-y*f,k=4.2/(4.2-w)*124;return[W/2+x*k,H/2+v*k,w]}
function line(Q,a){c.beginPath();Q.forEach((s,k)=>{const p=pr(s[0],a,s[1]);k?c.lineTo(p[0],p[1]):c.moveTo(p[0],p[1])})}
function centre(){c.lineCap='round';c.strokeStyle='#fff';c.lineWidth=5;D.marks.forEach(m=>{const a=pr(0,0,m[0]),b=pr(0,0,m[1]);c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);c.stroke()})}
function draw(){c.setTransform(R,0,0,R,0,0);c.fillStyle='#0d0e12';c.fillRect(0,0,W,H);let done=false;
 P.map(p=>[pr(1,p.a,.5)[2],p]).sort((a,b)=>a[0]-b[0]).forEach(([z,p])=>{if(!done&&z>0){centre();done=true}
  line([[0,0],[1.02,0],[1.02,p.end],[0,p.end]],p.a);c.closePath();c.fillStyle=`rgba(${p.hue},.04)`;c.fill();c.strokeStyle=`rgba(${p.hue},.2)`;c.lineWidth=.6;c.stroke();
  p.S.forEach(Q=>{line(Q,p.a);const on=pick===p;c.strokeStyle=on?'#fff':`rgba(${p.hue},${pick?.3:Math.max(.3,.55+.19*(z+1.2))})`;c.lineWidth=on?2.4:1.5;c.lineJoin='round';c.stroke()})});
 centre()}
function kick(){if(!run){run=true;requestAnimationFrame(t=>{was=t;tick(t)})}}
function tick(t){const d=Math.max(0,Math.min(50,t-was));was=t;if(play&&!drag)ry+=d*.0003;
 if(to!==null){rx+=(to-rx)*Math.min(1,d*.006);if(Math.abs(to-rx)<.004){rx=to;to=null}}draw();if(play||to!==null)requestAnimationFrame(tick);else run=false}
const word=()=>$('play').textContent=play?'Pause':'Turn by itself';
$('top').onclick=()=>{to=1.5;kick()};$('side').onclick=()=>{to=.12;kick()};$('play').onclick=()=>{play=!play;word();kick()};
cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];moved=0;to=null;cv.setPointerCapture(e.pointerId)};
cv.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag[0],dy=e.clientY-drag[1];moved+=Math.abs(dx)+Math.abs(dy);ry-=dx*.01;rx=Math.max(-1.5,Math.min(1.5,rx+dy*.01));drag=[e.clientX,e.clientY];draw()};
cv.onpointerup=e=>{drag=null;if(moved>6)return;const b=cv.getBoundingClientRect(),x=(e.clientX-b.left)*W/b.width,y=(e.clientY-b.top)*H/b.height;let best=18;pick=null;
 P.forEach(p=>p.S.forEach(Q=>Q.forEach(s=>{if(s[0]<.15)return;const q=pr(s[0],p.a,s[1]),d=Math.hypot(q[0]-x,q[1]-y)-q[2]*2;if(d<best){best=d;pick=p}})));
 $('who').textContent=pick?pick.name:'Drag to turn. Tap a line to name it.';draw()};
cv.onpointercancel=()=>{drag=null};
cv.onkeydown=e=>{const m={ArrowLeft:[.15,0],ArrowRight:[-.15,0],ArrowUp:[0,-.15],ArrowDown:[0,.15]}[e.key];if(m){e.preventDefault();to=null;ry+=m[0];rx=Math.max(-1.5,Math.min(1.5,rx+m[1]));draw()}};
draw();word();if(play)kick();
</script></body></html>
"""
