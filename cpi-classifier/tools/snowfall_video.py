#!/usr/bin/env python3
"""
snowfall_video.py - a Christmassy video of your classified CPI ice crystals falling like
snow: a night sky, twinkling stars and fairy lights, and the crystals drifting down with a
gentle flutter, near ones bigger, brighter and faster than far ones.

It reads the classifications exported from the web site (Progress page -> "Download CSV";
administrators get everyone's), the same file as make_gallery.py, and uses the agreed,
in-focus, uncut particles.

    python3 tools/snowfall_video.py cpi-labels.csv --data /var/www/cpi/data
    python3 tools/snowfall_video.py cpi-labels.csv --classes dendrite,plate,rosette,column \\
        --seconds 30 --title "Merry Christmas" --subtitle "Ice crystals imaged by the CPI" \\
        --out snowfall.mp4
    python3 tools/snowfall_video.py cpi-labels.csv --preview      # one frame as PNG, quick

Useful options (all have sensible defaults):
  --seconds S          length (default 30)
  --size WxH           1920x1080 (default), 1080x1920 for a phone, 3840x2160 for 4K
  --fps N              frames per second (default 30)
  --density N          crystals on screen at once (default 45)
  --count N            different crystals to use (default 250; reused if fewer)
  --classes a,b,c      only these classes (default: all but small / unusable / artefact)
  --project P / --flights a,b    only particles from these projects or flights
  --min-people N --min-agree F   as for make_gallery.py (default 1 and 0.6)
  --speed F            fall speed factor (default 1); --flutter F: sway factor (default 1)
  --title / --subtitle text shown in the middle, fading in and out (default none)
  --no-lights          leave out the fairy lights; --no-stars the stars
  --seed N             a different choice and arrangement
Writes MP4 (H.264, plays everywhere, including PowerPoint and phones). Needs numpy,
pillow and ffmpeg (sudo apt install ffmpeg). Add music afterwards with e.g.
    ffmpeg -i snowfall.mp4 -i music.mp3 -c:v copy -shortest snowfall_music.mp4
"""
import argparse
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_gallery import LEAVE_OUT, consensus, load_flight, load_particle, read_labels  # noqa: E402


# ---------------------------------------------------------------- choosing crystals
def choose(a):
    votes = read_labels(a.labels)
    if not votes:
        sys.exit(f"No classifications in {a.labels}")
    want_cls = {c.strip() for c in a.classes.split(",")} if a.classes else None
    want_fl = set(a.flights.split(",")) if a.flights else None
    want_pr = {p.strip().lower() for p in a.project.split(",")} if a.project else None
    flights, cands = {}, []
    for pid, v in votes.items():
        try:
            fid, stem, idx = pid.rsplit(":", 2)
        except ValueError:
            continue
        if want_fl and fid not in want_fl:
            continue
        r = consensus(v, a.min_people, a.min_agree, False)
        if not r:
            continue
        (lab, _), agree = r
        if (want_cls and lab not in want_cls) or (not want_cls and lab in LEAVE_OUT):
            continue
        if fid not in flights:
            try:
                flights[fid] = load_flight(a.data, fid)
            except (OSError, KeyError, ValueError):
                flights[fid] = None
        F = flights[fid]
        if not F or (want_pr and F["campaign"].lower() not in want_pr):
            continue
        path = os.path.join(F["dir"], "img", stem, f"{idx}.png")
        if not os.path.exists(path):
            continue
        row = F["row"].get((stem, int(idx)))
        c = F["cols"]
        edge = float(c["edge_touch"][row]) if row is not None and "edge_touch" in c else 0.0
        focus = float(c["focus"][row]) if row is not None and "focus" in c else float("nan")
        if edge > 0:
            continue                                   # cut off at the edge: not snow-like
        cands.append({"pid": pid, "path": path, "cls": lab, "agree": agree,
                      "focus": focus if math.isfinite(focus) else 0.0})
    if not cands:
        sys.exit("No classified particles with images match those settings")
    rnd = random.Random(a.seed)
    rnd.shuffle(cands)
    # mostly the sharpest and best agreed, a balance of classes
    by = defaultdict(list)
    for c in cands:
        by[c["cls"]].append(c)
    for k in by:
        by[k].sort(key=lambda c: (-c["agree"], -c["focus"]))
        by[k] = by[k][:max(4, a.count)]
    picked, i = [], 0
    while len(picked) < a.count and any(by.values()):
        for k in sorted(by):
            if by[k]:
                picked.append(by[k].pop(0))
        i += 1
    rnd.shuffle(picked)
    counts = defaultdict(int)
    for c in picked:
        counts[c["cls"]] += 1
    print(f"{len(picked)} crystals: " + ", ".join(f"{k} {n}" for k, n in sorted(counts.items())))
    return picked


def ice_sprite(path, glow=True):
    """The crystal as a glowing icy-white RGBA image on transparent: CPI pictures are dark
    crystals on a light background, so they are turned round, with a soft blue halo."""
    rgba, _ = load_particle(path, "grey")
    g, al = rgba[..., 0], rgba[..., 3]
    h, w = g.shape
    if min(h, w) < 4 or al.max() < 0.3:
        return None
    # inside the crystal, darker in the CPI picture = brighter ice; keep some texture
    bright = 0.62 + 0.38 * (1.0 - g)
    ice = np.array([0.86, 0.94, 1.0], dtype=np.float32)
    rgb = np.clip(bright[..., None] * ice[None, None, :] + 0.12 * (1 - g)[..., None], 0, 1)
    pad = max(4, int(0.18 * max(h, w))) if glow else 2
    out = np.zeros((h + 2 * pad, w + 2 * pad, 4), dtype=np.float32)
    out[pad:pad + h, pad:pad + w, :3] = rgb
    out[pad:pad + h, pad:pad + w, 3] = al
    im = Image.fromarray((out * 255).astype(np.uint8), "RGBA")
    if glow:
        a8 = Image.fromarray((out[..., 3] * 255).astype(np.uint8), "L")
        halo = a8.filter(ImageFilter.GaussianBlur(pad * 0.45))
        hal = np.asarray(halo, dtype=np.float32) / 255.0 * 0.55
        base = np.zeros_like(out)
        base[..., :3] = np.array([0.55, 0.75, 1.0], dtype=np.float32)
        base[..., 3] = hal
        bim = Image.fromarray((base * 255).astype(np.uint8), "RGBA")
        bim.alpha_composite(im)
        im = bim
    return im


# ---------------------------------------------------------------- the scene
def background(W, H, rnd, stars=True):
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    top = np.array([6, 10, 32], dtype=np.float32)       # deep night blue
    mid = np.array([14, 30, 70], dtype=np.float32)
    bot = np.array([22, 52, 78], dtype=np.float32)      # a cold teal glow near the ground
    col = np.where(y < 0.6, top + (mid - top) * (y / 0.6), mid + (bot - mid) * ((y - 0.6) / 0.4))
    img = np.repeat(col[:, None, :], W, axis=1).reshape(H, W, 3)
    # a soft moon-glow, top right
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy, r = W * 0.82, H * 0.14, min(W, H) * 0.5
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    img += (np.clip(1 - d, 0, 1) ** 2.2)[..., None] * np.array([40, 46, 60], dtype=np.float32)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    star_list = []
    if stars:
        for _ in range(int(W * H / 9000)):
            star_list.append((rnd.uniform(0, W), rnd.uniform(0, H * 0.75) ** 1.0,
                              rnd.uniform(0.4, 1.6), rnd.uniform(0.3, 1.0), rnd.uniform(0.3, 2.0), rnd.uniform(0, 6.3)))
    im = im.filter(ImageFilter.GaussianBlur(0.6))
    # a snowy ground: soft drifts at the bottom, drawn in front of the crystals so they land in it
    ground = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(ground)
    base = H * 0.93
    for k, (amp, shade) in enumerate(((H * 0.035, (205, 222, 240)), (H * 0.025, (232, 241, 252)))):
        pts = [(0, H)]
        ph = rnd.uniform(0, 6.3)
        for x in range(0, W + 20, 20):
            pts.append((x, base + k * H * 0.025 - amp * (0.6 + 0.4 * math.sin(x / W * 6.3 * (1.3 + k) + ph))))
        pts.append((W, H))
        gd.polygon(pts, fill=shade + (255,))
    ground = ground.filter(ImageFilter.GaussianBlur(1.5))
    return im, star_list, ground


def fairy_lights(W, H, rnd, n=None):
    """A string of warm lights swagged across the top of the picture."""
    n = n or max(14, W // 90)
    cols = [(255, 70, 60), (255, 200, 80), (70, 220, 120), (90, 170, 255), (255, 140, 200)]
    lights, wire = [], []
    swags = 4
    for i in range(n + 1):
        x = W * i / n
        s = (x / W * swags) % 1.0
        y = H * 0.035 + H * 0.06 * math.sin(math.pi * s)
        wire.append((x, y))
        if 0 < i < n:
            lights.append((x, y + 6, cols[i % len(cols)], rnd.uniform(0.6, 1.6), rnd.uniform(0, 6.3)))
    return wire, lights


def glow_dot(radius, colour):
    s = int(radius * 6) | 1
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    d = np.sqrt((xx - s // 2) ** 2 + (yy - s // 2) ** 2)
    a = np.clip(np.exp(-(d / (radius * 1.4)) ** 2) * 0.9 + (d < radius * 0.55) * 0.6, 0, 1)
    out = np.zeros((s, s, 4), dtype=np.float32)
    out[..., :3] = np.array(colour, dtype=np.float32) / 255.0
    out[..., :3] += (d < radius * 0.4)[..., None] * 0.5             # a white-hot centre
    out[..., 3] = a
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8), "RGBA")


def font(size, bold=False):
    names = (["DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf"] if bold else
             ["DejaVuSerif-Italic.ttf", "DejaVuSerif.ttf", "LiberationSerif-Italic.ttf"])
    for n in names:
        for d in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation", ""):
            try:
                return ImageFont.truetype(os.path.join(d, n) if d else n, size)
            except OSError:
                pass
    return ImageFont.load_default()


def wrap(d, txt, f, width):
    """Lines of txt no wider than width, broken at spaces (balanced, so two lines are similar)."""
    if not txt:
        return []
    words = txt.split()
    for n in range(1, len(words) + 1):
        per = math.ceil(len(txt) / n)
        lines, cur = [], ""
        for w in words:
            if cur and len(cur) + 1 + len(w) > per + 6:
                lines.append(cur); cur = w
            else:
                cur = f"{cur} {w}".strip()
        lines.append(cur)
        if all(d.textlength(l, font=f) <= width for l in lines):
            return lines
    return [txt]


class Flake:
    def __init__(self, sprite_set, W, H, rnd, a, warm=False):
        self.rnd, self.W, self.H, self.a = rnd, W, H, a
        self.sprites = sprite_set
        self.reset(warm)

    def reset(self, warm=False):
        r, W, H, a = self.rnd, self.W, self.H, self.a
        self.src = r.choice(self.sprites)
        self.depth = r.random() ** 1.3                      # 0 far .. 1 near; more far than near
        size = H * (0.035 + 0.11 * self.depth) * r.uniform(0.75, 1.25)
        w, h = self.src.size
        k = size / max(w, h)
        im = self.src.resize((max(2, int(w * k)), max(2, int(h * k))), Image.LANCZOS)
        if self.depth < 0.35:                               # far away: softer and dimmer
            im = im.filter(ImageFilter.GaussianBlur(1.2 * (0.35 - self.depth) / 0.35 + 0.3))
        dim = 0.45 + 0.55 * self.depth
        arr = np.asarray(im, dtype=np.float32)
        arr[..., 3] *= dim
        self.im = Image.fromarray(arr.astype(np.uint8), "RGBA")
        self.size = max(self.im.size)
        self.vy = H * (0.045 + 0.10 * self.depth) * r.uniform(0.8, 1.2) * a.speed      # px / s
        self.sway = W * (0.006 + 0.022 * self.depth) * r.uniform(0.6, 1.4) * a.flutter
        self.fs = r.uniform(0.12, 0.3)                      # slow sway (Hz)
        self.ff = r.uniform(0.9, 1.8)                        # flutter (Hz)
        self.ph1, self.ph2, self.ph3 = r.uniform(0, 6.3), r.uniform(0, 6.3), r.uniform(0, 6.3)
        self.ang0 = r.uniform(0, 360)
        self.tilt = r.uniform(8, 22) * a.flutter             # rocking, degrees
        self.spin = r.uniform(-14, 14)                       # slow turning, degrees / s
        self.drift = W * r.uniform(-0.006, 0.012)            # a light breeze
        self.x0 = r.uniform(-0.05, 1.05) * W
        self.y = (r.uniform(-0.1, 1.0) * H) if warm else -self.size * r.uniform(0.6, 2.5)
        self.age = 0.0

    def step(self, t, dt):
        self.age += dt
        flutter = math.sin(2 * math.pi * self.ff * t + self.ph2)
        # falling: a touch faster while edge-on in the flutter, like a real fluttering flake
        self.y += self.vy * dt * (1 + 0.18 * abs(flutter))
        x = (self.x0 + self.drift * self.age + self.sway * math.sin(2 * math.pi * self.fs * t + self.ph1)
             + 0.18 * self.sway * flutter)
        ang = self.ang0 + self.spin * self.age + self.tilt * math.sin(2 * math.pi * self.ff * 0.5 * t + self.ph3)
        if self.y - self.size > self.H * 0.97:
            self.reset()
        return x, self.y, ang


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", help="classifications CSV downloaded from the site (Progress -> Download CSV)")
    ap.add_argument("--data", default="/var/www/cpi/data", help="the site's data folder")
    ap.add_argument("--out", default="snowfall.mp4")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--density", type=int, default=45)
    ap.add_argument("--count", type=int, default=250)
    ap.add_argument("--classes")
    ap.add_argument("--project")
    ap.add_argument("--flights")
    ap.add_argument("--min-people", type=int, default=1)
    ap.add_argument("--min-agree", type=float, default=0.6)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--flutter", type=float, default=1.0)
    ap.add_argument("--title", default="")
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--no-lights", action="store_true")
    ap.add_argument("--no-stars", action="store_true")
    ap.add_argument("--crf", type=int, default=20, help="video quality, lower is better (default 20)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--preview", action="store_true", help="write one frame (snowfall_preview.png) and stop")
    a = ap.parse_args()

    W, H = (int(v) for v in a.size.lower().split("x"))
    W, H = W - W % 2, H - H % 2
    rnd = random.Random(a.seed)
    if not a.preview and not shutil.which("ffmpeg"):
        sys.exit("Needs ffmpeg: sudo apt install ffmpeg")

    picked = choose(a)
    sprites = []
    for c in picked:
        try:
            s = ice_sprite(c["path"])
        except Exception:
            s = None
        if s is not None:
            sprites.append(s)
    if not sprites:
        sys.exit("None of the chosen pictures could be read")

    bg, stars, ground = background(W, H, rnd, not a.no_stars)
    dust = [[rnd.uniform(0, W), rnd.uniform(0, H), rnd.uniform(0.6, 2.2), rnd.uniform(0, 6.3)]
            for _ in range(int(W * H / 14000))]          # fine snow dust far away
    wire, lights = ([], []) if a.no_lights else fairy_lights(W, H, rnd)
    light_dots = {}
    for _, _, col, _, _ in lights:
        if col not in light_dots:
            light_dots[col] = glow_dot(max(5, H / 105), col)
    if wire:
        d = ImageDraw.Draw(bg)
        d.line(wire, fill=(30, 45, 35, 255), width=max(2, H // 540), joint="curve")
    star_dot = glow_dot(1.6, (255, 250, 230))
    flakes = sorted((Flake(sprites, W, H, rnd, a, warm=True) for _ in range(a.density)), key=lambda f: f.depth)
    m = min(W, H)                                        # so text suits landscape and portrait alike
    tfont, sfont = font(int(m * 0.085), bold=True), font(int(m * 0.034))

    def text_layer(t, total):
        if not (a.title or a.subtitle):
            return None
        fade = min(1.0, max(0.0, (t - 1.5) / 2.0)) * min(1.0, max(0.0, (total - t - 0.5) / 2.0))
        if fade <= 0:
            return None
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        y = H * 0.40
        for txt, f, col in ((a.title, tfont, (255, 244, 220)), (a.subtitle, sfont, (215, 232, 255))):
            for line in wrap(d, txt, f, W * 0.82):
                bb = d.textbbox((0, 0), line, font=f)
                x = (W - (bb[2] - bb[0])) / 2
                d.text((x + 3, y + 3), line, font=f, fill=(0, 0, 20, int(150 * fade)))
                d.text((x, y), line, font=f, fill=col + (int(255 * fade),))
                y += f.size * 1.35
            if txt:
                y += f.size * 0.45
        return lay.filter(ImageFilter.GaussianBlur(0.4))

    def frame(t, dt):
        im = bg.copy()
        for (x, y, r0, b, f, ph) in stars:
            tw = 0.55 + 0.45 * math.sin(2 * math.pi * f * t + ph)
            if tw * b > 0.45:
                s = star_dot if r0 > 1.0 else star_dot.resize((5, 5))
                im.alpha_composite(s if tw * b > 0.75 else Image.blend(Image.new("RGBA", s.size, (0, 0, 0, 0)), s, tw * b),
                                   (int(x) - s.size[0] // 2, int(y) - s.size[1] // 2))
        for (x, y, col, f, ph) in lights:
            on = 0.8 + 0.2 * math.sin(2 * math.pi * 0.35 * f * t + ph)
            s = light_dots[col]
            if on < 0.98:
                s = Image.blend(Image.new("RGBA", s.size, (0, 0, 0, 0)), s, on)
            im.alpha_composite(s, (int(x) - s.size[0] // 2, int(y) - s.size[1] // 2))
        dd = ImageDraw.Draw(im)
        for p in dust:
            p[1] += H * 0.03 * p[2] * a.speed * dt
            if p[1] > H:
                p[1] -= H
            x = p[0] + W * 0.004 * math.sin(0.5 * t + p[3])
            r = p[2] * H / 1080
            dd.ellipse([x - r, p[1] - r, x + r, p[1] + r], fill=(220, 232, 255, int(70 + 40 * p[2])))
        txt = text_layer(t, a.seconds)
        for i, fl in enumerate(flakes):
            if txt is not None and i == len(flakes) // 2:
                im.alpha_composite(txt)               # far flakes behind the words, near ones in front
                txt = None
            x, y, ang = fl.step(t, dt)
            s = fl.im.rotate(ang, resample=Image.BICUBIC, expand=True)
            px, py = int(x - s.size[0] / 2), int(y - s.size[1] / 2)
            if px > W or py > H or px + s.size[0] < 0 or py + s.size[1] < 0:
                continue
            im.alpha_composite(s, (max(px, 0), max(py, 0)),
                               (max(-px, 0), max(-py, 0)))
        if txt is not None:
            im.alpha_composite(txt)
        im.alpha_composite(ground)
        return im.convert("RGB")

    if a.preview:
        out = os.path.splitext(a.out)[0] + "_preview.png"
        for k in range(int(a.fps * 4)):                     # let things settle into motion
            fr = frame(k / a.fps, 1 / a.fps)
        fr.save(out)
        print(f"wrote {out}")
        return

    nframes = int(round(a.seconds * a.fps))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(a.crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    try:
        for k in range(nframes):
            p.stdin.write(frame(k / a.fps, 1 / a.fps).tobytes())
            if k % a.fps == 0:
                el = time.time() - t0
                left = el / (k + 1) * (nframes - k - 1)
                print(f"\r  frame {k + 1}/{nframes}, about {left:.0f} s to go   ", end="", flush=True)
    finally:
        p.stdin.close()
        p.wait()
    print(f"\nwrote {a.out} ({nframes} frames, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
