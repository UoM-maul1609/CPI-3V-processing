#!/usr/bin/env python3
"""
snowfall_video.py - a Christmassy video of your classified CPI ice crystals falling like
snow: a night sky, twinkling stars and fairy lights, and the crystals drifting down with a
gentle flutter, near ones bigger, brighter and faster than far ones.

It reads everyone's classifications straight from the site's database (or a CSV exported
from the Progress page, as for make_gallery.py) and uses the agreed, in-focus, uncut
particles.

    python3 tools/snowfall_video.py                 # everyone's classifications, from the site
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
  --classes a,b,c      only these classes (default: all but small / unusable / artefact, and
                       droplet, quasi-sphere, liquid + ice, irregular and fragment: see --exclude)
  --size-range A B     each crystal falls at a random size from A to B screen pixels (at 1080p;
                       default 70 190), taken from the largest, most detailed pictures
  --to-scale           all at one true scale instead (--zoom, default 3 screen pixels per CPI
                       pixel), with a scale bar; --min-size N drops ones under N pixels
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
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import types
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_gallery import LEAVE_OUT, Q, _dequantise, consensus, read_labels  # noqa: E402


def load_flight(data_dir, fid, want=("f", "i", "focus", "edge_touch", "len")):
    """A flight's pixel size and a few catalogue columns, with a quick (file, index) -> row
    lookup that stays fast for flights of millions of particles."""
    fdir = os.path.join(data_dir, "flights", fid)
    with open(os.path.join(fdir, "catalog.json"), encoding="utf-8") as fh:
        c = json.load(fh)
    meta = {}
    try:
        with open(os.path.join(fdir, "meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
    except OSError:
        pass
    n = int(c["n"])
    cols = {}
    if "colfiles" in c:
        for k in want:
            spec = c["colfiles"]["cols"].get(k)
            if spec:
                raw = np.fromfile(os.path.join(fdir, c["colfiles"]["dir"], k + ".bin"), dtype=Q[spec[0]], count=n)
                cols[k] = _dequantise(raw, spec[2]) if spec[0] == "q16" else raw
    elif "bin" in c:
        buf = open(os.path.join(fdir, c["bin"]["file"]), "rb").read()
        for k in want:
            if k in c["bin"]["cols"]:
                t, off = c["bin"]["cols"][k]
                cols[k] = np.frombuffer(buf, dtype=Q[t], count=n, offset=off)
    else:
        for k in want:
            if k in c["cols"]:
                cols[k] = np.array([np.nan if v is None else v for v in c["cols"][k]], dtype=float)
    key = cols["f"].astype(np.int64) * (1 << 32) + cols["i"].astype(np.int64)
    order = np.argsort(key, kind="stable")
    stem_no = {st: j for j, st in enumerate(c["files"])}

    def row(sk):
        stem, idx = sk
        j = stem_no.get(stem)
        if j is None:
            return None
        kk = j * (1 << 32) + idx
        p = np.searchsorted(key, kk, sorter=order)
        return int(order[p]) if p < n and key[order[p]] == kk else None

    return {"dir": fdir, "pixel_um": float(meta.get("pixel_um") or 2.3), "cols": cols,
            "row": types.SimpleNamespace(get=row),
            "campaign": meta.get("campaign") or "", "label": meta.get("label") or fid}


# ---------------------------------------------------------------- choosing crystals
SITE_API = ["/var/www/cpi/cpi3v/cpi-classifier/web/api", "/var/www/cpi/cpi3v/web/api", "/var/www/cpi/web/api"]
PHP_DUMP = r"""
require $argv[1] . '/lib.php';
$out = fopen('php://stdout', 'w');
fputcsv($out, ['pid', 'label', 'made_of', 'flags']);
$st = db()->query('SELECT pid, label, made_of, flags FROM labels WHERE label IS NOT NULL');
while ($r = $st->fetch(PDO::FETCH_NUM)) fputcsv($out, $r);
"""


def labels_from_site(api_dir, dest):
    """Everyone's classifications, read from the site's database with its own settings
    (web/api/config.php), into a CSV like the one the Progress page downloads."""
    dirs = [api_dir] if api_dir else SITE_API
    api = next((d for d in dirs if os.path.exists(os.path.join(d, "lib.php"))), None)
    if not api:
        sys.exit("Can't find the site's web/api folder: give it with --site-api, or download the CSV "
                 "from the Progress page and give its name instead of 'site'")
    if not shutil.which("php"):
        sys.exit("Reading from the site needs PHP on the command line (it's the site's own code)")
    cmd = ["php", "-r", PHP_DUMP, api]
    if not os.access(os.path.join(api, "config.php"), os.R_OK):
        cmd = ["sudo", "-u", "www-data"] + cmd          # config.php holds the database password
        print("Reading the classifications as the web server (sudo may ask for your password)")
    with open(dest, "w") as fh:
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        sys.exit("Couldn't read the classifications from the site:\n" + r.stderr.strip())
    return dest


def choose(a):
    if a.labels == "site":
        a.labels = labels_from_site(a.site_api, os.path.splitext(a.out)[0] + "_labels.csv")
    votes = read_labels(a.labels)
    if not votes:
        sys.exit(f"No classifications in {a.labels}")
    want_cls = {c.strip() for c in a.classes.split(",")} if a.classes else None
    skip = set(LEAVE_OUT) | {c.strip() for c in (a.exclude or "").split(",") if c.strip()}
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
        if (want_cls and lab not in want_cls) or (not want_cls and lab in skip):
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
        if edge > 0 and not a.include_cut:
            continue                                   # cut off at the edge: not snow-like
        L = float(c["len"][row]) if row is not None and "len" in c else float("nan")
        if math.isfinite(L) and a.to_scale and L / F["pixel_um"] * a.zoom < a.min_size:
            continue                                   # too small on screen to show any detail
        cands.append({"pid": pid, "path": path, "cls": lab, "agree": agree, "fdir": F["dir"], "stem": stem,
                      "idx": idx, "px": F["pixel_um"], "focus": focus if math.isfinite(focus) else 0.0,
                      "len_px": L / F["pixel_um"] if math.isfinite(L) else 0.0})
    if not cands:
        sys.exit("No classified particles with images match those settings")
    rnd = random.Random(a.seed)
    rnd.shuffle(cands)
    # mostly the sharpest and best agreed, a balance of classes
    by = defaultdict(list)
    for c in cands:
        by[c["cls"]].append(c)
    for k in by:
        if a.to_scale:
            by[k].sort(key=lambda c: (-c["agree"], -c["focus"]))
        else:
            # the biggest pictures (the most detail, shrunk to size on screen), well agreed and sharp
            by[k].sort(key=lambda c: (-c["len_px"] * (0.5 + 0.5 * c["agree"]) * (1 + min(c["focus"], 1)),))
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


_BND = {}


def outline(c):
    """The particle's outline from the site (flights/<id>/bnd/<stem>.json), as [(x, y), ...]
    in image pixels, or None."""
    key = (c["fdir"], c["stem"])
    if key not in _BND:
        try:
            with open(os.path.join(c["fdir"], "bnd", c["stem"] + ".json"), encoding="utf-8") as fh:
                _BND[key] = json.load(fh)
        except (OSError, ValueError):
            _BND[key] = {}
    xy = _BND[key].get(str(c["idx"]))
    if not xy or len(xy) < 6:
        return None
    return list(zip(xy[0::2], xy[1::2]))


def cutout(c, style):
    """The crystal cut out of its picture along its measured outline (soft-edged, a pixel
    outside it so nothing of the crystal is lost), at the picture's own resolution.
    Returns (RGBA uint8 array, background colour of the picture)."""
    im = Image.open(c["path"]).convert("RGB")
    W, H = im.size
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    lum = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    poly = outline(c)
    if poly:
        k = 4                                          # drawn 4x larger, then shrunk: smooth edges
        m = Image.new("L", (W * k, H * k), 0)
        ImageDraw.Draw(m).polygon([(x * k, y * k) for x, y in poly], fill=255)
        m = m.resize((W, H), Image.BOX).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(0.6))
        mask = np.asarray(m, dtype=np.float32) / 255.0
    else:                                              # no outline saved: by brightness instead
        bg0 = float(np.percentile(lum, 95))
        mask = np.clip((bg0 - lum) / max(0.10 * bg0, 0.02), 0, 1)
        mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
                          .filter(ImageFilter.GaussianBlur(0.8)), dtype=np.float32) / 255.0
    if mask.max() < 0.5:
        return None, None
    out_px = mask < 0.05
    bgc = np.median(rgb[out_px], axis=0) if out_px.sum() > 20 else np.percentile(rgb.reshape(-1, 3), 90, axis=0)
    bg = float(bgc @ np.array([0.299, 0.587, 0.114]))
    # the saved outline can be a simplified shape that bridges the gaps between a crystal's
    # arms: keep only what really differs from the background (plus enclosed parts of it)
    try:
        from scipy import ndimage as ndi
        noise = float(np.std(lum[out_px])) if out_px.sum() > 20 else 0.01
        part = np.abs(lum - bg) > max(0.035, 3.5 * noise)
        part = ndi.binary_fill_holes(ndi.binary_dilation(part, iterations=1))
        part = ndi.binary_opening(part, iterations=1) | (part & (mask > 0.98))
        soft = np.asarray(Image.fromarray(part.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(0.7)),
                          dtype=np.float32) / 255.0
        if (soft * mask).sum() > 0.3 * mask.sum():           # don't let it eat a faint crystal
            mask = mask * soft
    except ImportError:
        pass
    ys, xs = np.nonzero(mask > 0.02)
    if not len(ys):
        return None, None
    y0, y1, x0, x1 = max(ys.min() - 2, 0), min(ys.max() + 3, H), max(xs.min() - 2, 0), min(xs.max() + 3, W)
    rgb, lum, mask = rgb[y0:y1, x0:x1], lum[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    if style == "night":
        # like dark-field lighting: what was dark in the picture (edges, ridges) glows icy
        # white, the clear inside of the crystal is a deeper translucent ice blue. The tones
        # are spread over the whole range within each crystal, so its detail always shows
        # (a uniformly dark column doesn't turn into a flat white bar)
        inside = mask > 0.5
        dev = bg - lum
        try:                                           # a touch of smoothing so noise isn't stretched too
            from scipy import ndimage as ndi
            dev = ndi.gaussian_filter(dev, 0.6)
        except ImportError:
            pass
        if inside.sum() > 10:
            d_in = dev[inside]
            lo, hi = np.percentile(d_in, 2), np.percentile(d_in, 99.5)
            lin = np.clip((dev - lo) / max(hi - lo, 1e-3), 0, 1)
            ranks = np.sort(d_in)
            eq = np.searchsorted(ranks, dev).astype(np.float32) / len(ranks)
            v = np.clip(0.7 * lin + 0.3 * eq, 0, 1)
        else:
            v = np.clip(dev / max(bg, 1e-3), 0, 1)
        glint = np.clip((lum - bg) / max(1 - bg, 0.05), 0, 1)
        body = np.array([0.20, 0.33, 0.58], dtype=np.float32)
        edge = np.array([0.94, 0.97, 1.0], dtype=np.float32)
        col = body + (edge - body) * (v ** 1.1)[..., None] + glint[..., None] * 0.35
        alpha = mask * (0.62 + 0.38 * np.maximum(v, glint))
    else:                                              # the picture as it is
        col, alpha = rgb, mask
    out = np.dstack([np.clip(col, 0, 1), np.clip(alpha, 0, 1)])
    return (out * 255).astype(np.uint8), bgc


def nice_length(um_max):
    best = 10
    for L in (10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000):
        if L <= um_max:
            best = L
    return best


# ---------------------------------------------------------------- the scene
def background(W, H, rnd, stars=True, style="night", match=None):
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    if style == "night":
        top = np.array([6, 10, 32], dtype=np.float32)       # deep night blue
        mid = np.array([14, 30, 70], dtype=np.float32)
        bot = np.array([22, 52, 78], dtype=np.float32)      # a cold teal glow near the ground
        glow = np.array([40, 46, 60], dtype=np.float32)
    else:
        # a pale winter sky that ends, where the crystals are, in the very colour of the
        # pictures' own background, so the cut-out edges don't show
        bot = np.asarray(match, dtype=np.float32) * 255
        mid = bot
        top = bot * np.array([0.80, 0.86, 0.95], dtype=np.float32)
        glow = np.array([18, 16, 8], dtype=np.float32)
        stars = False
    col = np.where(y < 0.25, top + (mid - top) * (y / 0.25), mid + (bot - mid) * ((y - 0.25) / 0.75))
    img = np.repeat(col[:, None, :], W, axis=1).reshape(H, W, 3)
    # a soft moon (or winter sun) glow, top right
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy, r = W * 0.82, H * 0.14, min(W, H) * 0.5
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    img += (np.clip(1 - d, 0, 1) ** 2.2)[..., None] * glow
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    star_list = []
    if stars:
        for _ in range(int(W * H / 9000)):
            star_list.append((rnd.uniform(0, W), rnd.uniform(0, H * 0.75) ** 1.0,
                              rnd.uniform(0.4, 1.6), rnd.uniform(0.3, 1.0), rnd.uniform(0.3, 2.0), rnd.uniform(0, 6.3)))
    im = im.filter(ImageFilter.GaussianBlur(0.6))
    # a snowy ground: soft drifts at the bottom, drawn in front of the crystals so they land in it
    ground = Image.new("RGBA", (W, H), (232, 241, 252, 0))   # snow-coloured even where clear: no dark fringe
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
    """Lines of txt no wider than width, broken at spaces (balanced, so two lines are similar).
    " · " or " | " in the text marks a line break of its own (the dot isn't shown)."""
    if not txt:
        return []
    parts = [p.strip() for p in re.split(r"\s+[·|]\s+", txt) if p.strip()]
    if len(parts) > 1:
        out = []
        for p in parts:                                # a small gap ("") between the parts
            out += ([""] if out else []) + wrap(d, p, f, width)
        return out
    if d.textlength(txt, font=f) > width:            # too long: break between sentences first
        sent = [x for x in re.split(r"(?<=[.!?])\s+", txt) if x]
        if len(sent) > 1 and all(d.textlength(x, font=f) <= width for x in sent):
            return sent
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


DULL = "droplet,sphere,liquidice,irregular,fragment"
def santa_hat(w):
    """A Santa hat, w pixels across the brim, drawn 4x larger and shrunk for smooth edges.
    Returns (RGBA image, brim centre x, brim bottom y) in the image's pixels."""
    k = 4
    W_, H_ = int(w * 1.45 * k), int(w * 1.15 * k)      # room on the right for the pom-pom
    im = Image.new("RGBA", (W_, H_), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    bw, bh = w * k, w * 0.26 * k                        # brim
    bx0, by1 = 0.12 * w * k, H_ - 1
    by0 = by1 - bh
    # the red cone, its tip flopping over to the right
    tip = (bx0 + bw * 1.08, by0 - w * 0.62 * k)
    cone = [(bx0 + bw * 0.06, by0 + bh * 0.4), (bx0 + bw * 0.30, by0 - w * 0.55 * k),
            (bx0 + bw * 0.62, by0 - w * 0.78 * k), tip, (bx0 + bw * 0.80, by0 - w * 0.30 * k),
            (bx0 + bw * 0.94, by0 + bh * 0.4)]
    d.polygon(cone, fill=(196, 24, 38, 255))
    d.polygon([(bx0 + bw * 0.55, by0 - w * 0.70 * k), tip, (bx0 + bw * 0.80, by0 - w * 0.30 * k),
               (bx0 + bw * 0.70, by0)], fill=(150, 14, 28, 255))           # shading on the fold
    # white fur brim and pom-pom
    r_ = bh / 2
    d.rounded_rectangle([bx0, by0, bx0 + bw, by1], radius=r_, fill=(246, 246, 250, 255))
    pr = w * 0.15 * k
    d.ellipse([tip[0] - pr, tip[1] - pr, tip[0] + pr, tip[1] + pr], fill=(250, 250, 252, 255))
    im = im.resize((W_ // k, H_ // k), Image.LANCZOS)
    return im, (bx0 + bw / 2) / k, by1 / k


def put_hat(im):
    """The crystal image with a Santa hat on its top, a little tilted, and room for it."""
    al = np.asarray(im.getchannel("A"))
    ys, xs = np.nonzero(al > 100)
    if not len(ys):
        return im
    top = ys.min()
    band = xs[ys < top + max(3, int(0.12 * (ys.max() - top)))]   # the crystal's top edge
    cx = float(np.median(band))
    width = (xs.max() - xs.min())
    hat, hx, hy = santa_hat(max(18, int(0.55 * width)))
    hat = hat.rotate(-12, resample=Image.BICUBIC, expand=True)  # jaunty angle
    ox, oy = int(cx - hat.size[0] * 0.43), int(top - hat.size[1] * 0.80)
    px0, py0 = min(0, ox), min(0, oy)
    canvas = Image.new("RGBA", (max(im.size[0], ox + hat.size[0]) - px0, max(im.size[1], oy + hat.size[1]) - py0),
                       (0, 0, 0, 0))
    canvas.alpha_composite(im, (-px0, -py0))
    canvas.alpha_composite(hat, (ox - px0, oy - py0))
    # keep the crystal at the centre of the picture, so it turns about itself
    cxi, cyi = -px0 + im.size[0] / 2, -py0 + im.size[1] / 2
    half_w = max(cxi, canvas.size[0] - cxi)
    half_h = max(cyi, canvas.size[1] - cyi)
    out = Image.new("RGBA", (int(2 * half_w), int(2 * half_h)), (0, 0, 0, 0))
    out.alpha_composite(canvas, (int(half_w - cxi), int(half_h - cyi)))
    out.info["hat"] = True
    return out


class Deck:
    """Hands out the crystal pictures in a shuffled order, each once; only when all have been
    used does it start again (and says so at the end)."""
    def __init__(self, items):
        self.items, self.left, self.rounds = list(items), [], 0

    def draw(self, r):
        if not self.left:
            self.left = self.items[:]
            r.shuffle(self.left)
            self.rounds += 1
        return self.left.pop()


GAP = 8          # screen pixels kept clear between crystals


def reach(im):
    """How far the crystal reaches from the sprite's centre, however it is turned (pixels)."""
    a = np.asarray(im.getchannel("A"))
    ys, xs = np.nonzero(a > 60)
    if not len(ys):
        return max(im.size) / 2
    cy, cx = (a.shape[0] - 1) / 2, (a.shape[1] - 1) / 2
    return float(np.sqrt(((ys - cy) ** 2 + (xs - cx) ** 2).max())) + 1


class Flake:
    def __init__(self, sprite_set, W, H, rnd, a, others=(), warm=False):
        self.rnd, self.W, self.H, self.a = rnd, W, H, a
        self.sprites = sprite_set
        self.reset(others, warm)

    def clear_of(self, others, x, y):
        return all(math.hypot(x - o.x, y - o.y) >= self.r + o.r + GAP for o in others if o is not self)

    def reset(self, others=(), warm=False):
        r, W, H, a = self.rnd, self.W, self.H, self.a
        # every crystal at the same scale (to scale), sharp; "depth" only sets speed and order
        self.im, self.r = self.sprites(r)
        self.depth = r.random()
        self.size = max(self.im.size)
        self.xoff = 0.0
        self.vy = H * (0.05 + 0.06 * self.depth) * r.uniform(0.85, 1.15) * a.speed      # px / s
        self.sway = W * (0.008 + 0.014 * self.depth) * r.uniform(0.6, 1.4) * a.flutter
        self.fs = r.uniform(0.08, 0.2) * a.flutter_rate      # slow sway (Hz)
        self.ff = r.uniform(0.3, 0.6) * a.flutter_rate       # flutter (Hz): a gentle rock, not a buzz
        self.ph1, self.ph2, self.ph3 = r.uniform(0, 6.3), r.uniform(0, 6.3), r.uniform(0, 6.3)
        self.ang0 = r.uniform(0, 360)
        self.tilt = r.uniform(6, 16) * a.flutter             # rocking, degrees
        self.spin = r.uniform(-8, 8) * a.flutter_rate        # slow turning, degrees / s
        if self.im.info.get("hat"):                          # hats stay on top: rock, don't turn
            self.ang0, self.spin, self.tilt = r.uniform(-8, 8), 0.0, r.uniform(5, 10) * a.flutter
        self.drift = W * r.uniform(-0.008, 0.008)            # light, varying air: no overall breeze one way
        self.age = 0.0
        # somewhere clear of the others (it waits higher up, out of sight, if there's no room)
        for k in range(60):
            self.x0 = r.uniform(0.0, 1.0) * W
            self.y = (r.uniform(-0.05, 0.9) * H) if warm else -self.r - r.uniform(0, H * 0.25) - k * self.r * 0.5
            self.x = self.x0
            if self.clear_of(others, self.x, self.y):
                break
        self.ang = self.ang0

    def step(self, t, dt):
        self.age += dt
        flutter = math.sin(2 * math.pi * self.ff * t + self.ph2)
        # falling: a touch faster while edge-on in the flutter, like a real fluttering flake
        self.y += self.vy * dt * (1 + 0.18 * abs(flutter))
        self.x = (self.x0 + self.xoff + self.drift * self.age + self.sway * math.sin(2 * math.pi * self.fs * t + self.ph1)
                  + 0.18 * self.sway * flutter)
        self.ang = self.ang0 + self.spin * self.age + self.tilt * math.sin(2 * math.pi * self.ff * 0.5 * t + self.ph3)


def keep_apart(flakes, W):
    """Nudge crystals that come too close: sideways apart, and the upper one held back
    (and slowed to the lower one's pace), so no two ever overlap."""
    for _ in range(3):
        moved = False
        for i in range(len(flakes)):
            a = flakes[i]
            for j in range(i + 1, len(flakes)):
                b = flakes[j]
                need = a.r + b.r + GAP
                dx, dy = b.x - a.x, b.y - a.y
                if abs(dx) >= need or abs(dy) >= need:
                    continue
                d = math.hypot(dx, dy)
                if d >= need:
                    continue
                ov = need - d
                if d < 1e-6:
                    dx, dy, d = 1.0, 0.0, 1.0
                ux, uy = dx / d, dy / d
                a.xoff -= ux * ov * 0.5; a.x -= ux * ov * 0.5
                b.xoff += ux * ov * 0.5; b.x += ux * ov * 0.5
                up, low = (a, b) if a.y < b.y else (b, a)
                up.y -= abs(uy) * ov
                up.vy = min(up.vy, low.vy)
                moved = True
        if not moved:
            break


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", nargs="?", default="site",
                    help="'site' (default) to read everyone's classifications from the site's database, "
                         "or a CSV downloaded from the site (Progress -> Download CSV)")
    ap.add_argument("--site-api", help="the site's web/api folder (found automatically)")
    ap.add_argument("--data", default="/var/www/cpi/data", help="the site's data folder")
    ap.add_argument("--out", default="snowfall.mp4")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--density", type=int, help="crystals on screen at once (default: enough to fill about 12%% of the picture)")
    ap.add_argument("--size-range", type=float, nargs=2, default=[70, 190], metavar=("MIN", "MAX"),
                    help="each crystal falls at a random size between these, in screen pixels at 1080p "
                         "(default 70 190); the largest, most detailed pictures are used, shrunk to fit")
    ap.add_argument("--max-enlarge", type=float, default=1.0,
                    help="never draw a crystal bigger than this many screen pixels per picture pixel "
                         "(at 1080p; default 1, so none look blocky)")
    ap.add_argument("--sizes", choices=["random", "ordered"], default="random",
                    help="random: each crystal a random size in --size-range (default); ordered: the "
                         "biggest crystals get the biggest sizes, the smallest the smallest")
    ap.add_argument("--include-cut", action="store_true",
                    help="also use crystals that touch the edge of the CPI picture (left out by default, "
                         "which drops many of the largest)")
    ap.add_argument("--to-scale", action="store_true",
                    help="instead, show every crystal at one true scale (--zoom), with a scale bar")
    ap.add_argument("--zoom", type=float, default=3.0,
                    help="with --to-scale: screen pixels per CPI pixel at 1080p (default 3)")
    ap.add_argument("--style", choices=["night", "day"], default="night",
                    help="night: glowing ice on a night sky (default); day: the pictures as imaged, on a "
                         "pale sky matched to their background")
    ap.add_argument("--no-scale-bar", action="store_true")
    ap.add_argument("--count", type=int, default=600,
                    help="different crystal pictures to choose (default 600); each is shown once, and "
                         "only reused if the video needs more crystals than this")
    ap.add_argument("--classes", help="only these classes (comma-separated ids)")
    ap.add_argument("--exclude", default=DULL,
                    help=f"classes to leave out (default {DULL}: little detail to see); --exclude '' keeps them")
    ap.add_argument("--min-size", type=float, default=60,
                    help="with --to-scale: leave out crystals smaller than this on screen, in pixels at "
                         "1080p (default 60), so there is detail to see")
    ap.add_argument("--project")
    ap.add_argument("--flights")
    ap.add_argument("--min-people", type=int, default=1)
    ap.add_argument("--min-agree", type=float, default=0.6)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--flutter", type=float, default=1.0, help="how far crystals sway and rock (default 1)")
    ap.add_argument("--flutter-rate", type=float, default=1.0,
                    help="how quickly they sway, rock and turn (default 1; 0.5 is half as fast)")
    ap.add_argument("--text-y", type=float, default=0.40,
                    help="where the title starts, as a fraction of the height from the top (default 0.40; "
                         "0.60 for lower down, clear of Instagram's caption at the bottom of a Reel)")
    ap.add_argument("--hats", type=int, default=0,
                    help="give this many crystals a Santa hat (default 0), more and more often after the first; "
                         "they stay upright and rock gently")
    ap.add_argument("--hats-after", type=float,
                    help="hats only on crystals that set off after this many seconds (default: once the "
                         "words have gone with --text-seconds, else 30%% of the way through)")
    ap.add_argument("--text-seconds", type=float,
                    help="show the title and subtitle only for the first this many seconds (they fade in "
                         "straight away and fade out by then); default: the whole video")
    ap.add_argument("--title", default="")
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--no-lights", action="store_true")
    ap.add_argument("--no-stars", action="store_true")
    ap.add_argument("--jobs", type=int, help="processor cores to draw frames on (default: up to 16)")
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
    # to scale: one scale for all (screen pixels per micrometre); otherwise each crystal falls
    # at a random size between --size-range's two values, shrunk from its full-detail picture
    ref_px = float(np.median([c["px"] for c in picked]))
    s_um = a.zoom * (H / 1080) / ref_px
    lo_px, hi_px = (v * H / 1080 for v in a.size_range)
    max_dim, min_dim = 0.55 * min(W, H), a.min_size * H / 1080
    bases, bgcs, too_big, too_small = [], [], 0, 0
    for c in picked:
        try:
            arr, bgc = cutout(c, a.style)
        except Exception:
            arr = None
        if arr is None:
            continue
        h, w = arr.shape[:2]
        if a.to_scale:
            k = s_um * c["px"]
            if max(h, w) * k > max_dim:
                too_big += 1; continue
            if max(h, w) * k < min_dim:
                too_small += 1; continue
        bases.append((Image.fromarray(arr, "RGBA"), c["px"]))
        bgcs.append(bgc)
    if not bases:
        sys.exit("None of the chosen crystals fit on the screen at this --zoom" if a.to_scale
                 else "None of the chosen pictures could be read")
    if too_big or too_small:
        print(f"left out {too_big} crystals too big for the screen and {too_small} too small to see at --zoom {a.zoom}")

    hats_after = a.hats_after if a.hats_after is not None else (a.text_seconds or 0.3 * a.seconds)
    hats = {"left": a.hats, "n": 0, "t": 0.0, "next": 1, "gap": 6}

    def render(base, k):
        im = base.resize((max(2, round(base.size[0] * k)), max(2, round(base.size[1] * k))), Image.LANCZOS)
        if hats["t"] >= hats_after:                   # only crystals that set off after --hats-after
            hats["n"] += 1
        if hats["left"] > 0 and hats["n"] == hats["next"]:
            # a crystal in a Santa hat, then more and more often: 6 crystals apart, then 5, 4 ... 1
            hats["next"] += hats["gap"]
            hats["gap"] = max(1, hats["gap"] - 1)
            hats["left"] -= 1
            im = put_hat(im)
            info = dict(im.info)
        else:
            info = {}
        if a.style == "night":                          # a faint cold halo
            pad = max(3, int(0.06 * max(im.size)))
            hl = Image.new("L", (im.size[0] + 2 * pad, im.size[1] + 2 * pad), 0)
            hl.paste(im.getchannel("A"), (pad, pad))
            hl = hl.filter(ImageFilter.GaussianBlur(pad * 0.5)).point(lambda v: int(v * 0.35))
            big = Image.new("RGBA", hl.size, (140, 190, 255, 0))
            big.putalpha(hl)
            big.alpha_composite(im, (pad, pad))
            im = big
        im.info.update(info)
        return im, reach(im)

    if a.to_scale:
        fixed = [render(b, s_um * px) for b, px in bases]
        deck_f = Deck(fixed)
        sprites = lambda r: deck_f.draw(r)
        mean_r = float(np.mean([rr for _, rr in fixed]))
    else:
        # never enlarge a picture beyond --max-enlarge (1 = its own pixels, at 1080p), so
        # small pictures never look blocky: they just fall a bit smaller
        up = a.max_enlarge * H / 1080
        usable = [b for b in bases if max(b[0].size) * up >= lo_px]
        if len(usable) < len(bases):
            print(f"left out {len(bases) - len(usable)} pictures too small to show at {lo_px:.0f}+ pixels without enlarging them")
        if not usable:
            sys.exit("All the chosen pictures are too small for --size-range; lower its first number")
        bases[:] = usable

        deck_b = Deck(bases)

        dims = np.log([max(b[0].size) for b in bases])
        dlo, dhi = float(dims.min()), float(dims.max())

        def sprites(r):
            b, _ = deck_b.draw(r)
            if a.sizes == "ordered":                    # bigger pictures drawn bigger, a little jitter
                t = (math.log(max(b.size)) - dlo) / max(dhi - dlo, 1e-6)
                size = lo_px * (hi_px / lo_px) ** t * r.uniform(0.92, 1.08)
            else:
                size = math.exp(r.uniform(math.log(lo_px), math.log(hi_px)))
            size = min(size, max(b.size) * up)
            return render(b, size / max(b.size))
        mean_r = 0.62 * math.sqrt(lo_px * hi_px)
    match = np.median(np.array(bgcs), axis=0)
    if a.density is None:
        area = (2 * mean_r + GAP) ** 2 * 0.8
        a.density = int(np.clip(0.12 * W * H / max(area, 1), 10, 80))
    print(f"{len(bases)} crystals, {a.density} on screen, " +
          (f"to scale: {1 / s_um:.2f} um per screen pixel" if a.to_scale else
           f"sizes {lo_px:.0f}-{hi_px:.0f} screen pixels"))

    bg, stars, ground = background(W, H, rnd, not a.no_stars, a.style, match)
    dust = [[rnd.uniform(0, W), rnd.uniform(0, H), rnd.uniform(0.6, 2.2), rnd.uniform(0, 6.3)]
            for _ in range(int(W * H / 14000))] if a.style == "night" else []   # fine snow dust far away
    if a.to_scale and not a.no_scale_bar:               # a scale bar, on the snow, bottom left
        L = nice_length(0.12 * W / s_um)
        n = L * s_um
        gd = ImageDraw.Draw(ground)
        x0, y0 = W * 0.04, H * 0.965
        gd.rectangle([x0, y0 - max(3, H / 300), x0 + n, y0], fill=(40, 55, 80, 255))
        f = font(int(min(W, H) * 0.024))
        gd.text((x0 + n + 12, y0 - min(W, H) * 0.024), f"{L} µm", font=f, fill=(40, 55, 80, 255))
    wire, lights = ([], []) if a.no_lights else fairy_lights(W, H, rnd)
    light_dots = {}
    for _, _, col, _, _ in lights:
        if col not in light_dots:
            light_dots[col] = glow_dot(max(5, H / 105), col)
    if wire:
        d = ImageDraw.Draw(bg)
        d.line(wire, fill=(30, 45, 35, 255), width=max(2, H // 540), joint="curve")
    star_dot = glow_dot(1.6, (255, 250, 230))
    flakes = []
    for _ in range(a.density):
        flakes.append(Flake(sprites, W, H, rnd, a, flakes, warm=True))
    flakes.sort(key=lambda f: f.depth)
    m = min(W, H)                                        # so text suits landscape and portrait alike
    tfont, sfont = font(int(m * 0.085), bold=True), font(int(m * 0.034))

    # --- 1. work out where everything is in every frame (quick, done in order) ---------------
    nframes = 1 if a.preview else int(round(a.seconds * a.fps))
    settle = int(a.fps * 4) if a.preview else 0         # the preview shows the scene after 4 s
    dt = 1 / a.fps
    reg, ids = [], {}                                    # every crystal picture used, once each

    def sid(im):
        if id(im) not in ids:
            ids[id(im)] = len(reg)
            reg.append(im)
        return ids[id(im)]

    plan = []
    for k in range(settle + nframes):
        t = k * dt
        hats["t"] = t
        for fl in flakes:
            fl.step(t, dt)
        for fl in flakes:
            if fl.y - fl.r > H * 0.97:
                fl.reset(flakes)
        keep_apart(flakes, W)
        for p_ in dust:
            p_[1] += H * 0.03 * p_[2] * a.speed * dt
            if p_[1] > H:
                p_[1] -= H
        if k >= settle:
            plan.append((t, [(sid(fl.im), fl.x, fl.y, fl.ang) for fl in flakes],
                         [(p_[0] + W * 0.004 * math.sin(0.5 * t + p_[3]), p_[1], p_[2]) for p_ in dust]))

    deck = locals().get("deck_b") or locals().get("deck_f")
    used = len(reg)
    if deck and deck.rounds > 1:
        print(f"note: the video needed {used} crystals but only {len(deck.items)} pictures were available, "
              f"so some appear more than once (a shorter video, lower --density or more classes avoids this)")
    else:
        print(f"{used} crystals, every one a different picture")

    # --- 2. things drawn the same way many times, made once --------------------------------
    star_small = star_dot.resize((5, 5))
    levels = 12

    def faded(img, f):
        if f >= 0.98:
            return img
        arr = np.asarray(img).copy()
        arr[..., 3] = (arr[..., 3] * f).astype(np.uint8)
        return Image.fromarray(arr, "RGBA")

    star_lv = {big: [faded(star_dot if big else star_small, (i + 1) / levels) for i in range(levels)] for big in (True, False)}
    light_lv = {c: [faded(d, (i + 1) / levels) for i in range(levels)] for c, d in light_dots.items()}
    text_full = None
    if a.title or a.subtitle:
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        y = H * a.text_y
        night = a.style == "night"
        tc, sc = ((255, 244, 220), (215, 232, 255)) if night else ((165, 20, 35), (20, 60, 40))
        shadow = (0, 0, 20) if night else (255, 255, 255)
        for txt, f, col in ((a.title, tfont, tc), (a.subtitle, sfont, sc)):
            for line in wrap(d, txt, f, W * 0.82):
                if not line:
                    y += f.size * 0.4
                    continue
                bb = d.textbbox((0, 0), line, font=f)
                x = (W - (bb[2] - bb[0])) / 2
                d.text((x + 3, y + 3), line, font=f, fill=shadow + (150,))
                d.text((x, y), line, font=f, fill=col + (255,))
                y += f.size * 1.35
            if txt:
                y += f.size * 0.45
        text_full = lay.filter(ImageFilter.GaussianBlur(0.4))
        if a.style == "night":
            # a soft dark glow behind the words, so crystals passing behind don't make them hard to read
            m_ = text_full.getchannel("A").filter(ImageFilter.MaxFilter(int(m * 0.02) | 1))
            glow = m_.filter(ImageFilter.GaussianBlur(m * 0.03)).point(lambda v: int(min(255, v * 2.2) * 0.62))
            under = Image.new("RGBA", (W, H), (6, 12, 34, 0))
            under.putalpha(glow)
            under.alpha_composite(text_full)
            text_full = under
        bb = text_full.getbbox()                         # keep just the part with words in it
        text_box = (bb[0], bb[1])
        text_full = text_full.crop(bb)
    text_cache = {}

    def text_at(t):
        if text_full is None:
            return None
        if a.text_seconds:                             # in quickly, gone by --text-seconds
            fade = min(1.0, max(0.0, (t - 0.3) / 1.0)) * min(1.0, max(0.0, (a.text_seconds - t) / 1.5))
        else:                                          # there for the whole video
            fade = min(1.0, max(0.0, (t - 1.5) / 2.0)) * min(1.0, max(0.0, (a.seconds - t - 0.5) / 2.0))
        q = round(fade * 24)
        if q <= 0:
            return None
        if q not in text_cache:
            text_cache[q] = faded(text_full, q / 24)
        return text_cache[q]

    STATE.update(dict(bg=bg, ground=ground, stars=stars, lights=lights, star_lv=star_lv, light_lv=light_lv,
                      levels=levels, reg=reg, text_at=text_at, text_box=text_box if text_full else None, W=W, H=H))

    # --- 3. draw the frames, on several processor cores at once ----------------------------
    if a.preview:
        out = os.path.splitext(a.out)[0] + "_preview.png"
        Image.fromarray(np.frombuffer(draw(plan[0]), np.uint8).reshape(H, W, 3)).save(out)
        print(f"wrote {out}")
        return
    jobs = max(1, a.jobs or min(os.cpu_count() or 1, 16))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(a.crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    try:
        if jobs > 1:
            import multiprocessing as mp
            pool = mp.get_context("fork").Pool(jobs)
            frames = pool.imap(draw, plan, chunksize=4)
        else:
            pool, frames = None, map(draw, plan)
        for k, fr in enumerate(frames):
            p.stdin.write(fr)
            if k % a.fps == 0:
                el = time.time() - t0
                left = el / (k + 1) * (nframes - k - 1)
                print(f"\r  frame {k + 1}/{nframes}, about {left:.0f} s to go   ", end="", flush=True)
        if pool:
            pool.close(); pool.join()
    finally:
        p.stdin.close()
        p.wait()
    print(f"\nwrote {a.out} ({nframes} frames, {time.time() - t0:.0f} s, {jobs} cores)")


STATE = {}


def draw(item):
    """One frame as raw RGB bytes (runs in a worker process)."""
    S = STATE
    t, crystals, dust = item
    W, H, lv = S["W"], S["H"], S["levels"]
    im = S["bg"].copy()
    for (x, y, r0, b, f, ph) in S["stars"]:
        v = (0.55 + 0.45 * math.sin(2 * math.pi * f * t + ph)) * b
        if v > 0.45:
            s = S["star_lv"][r0 > 1.0][min(lv - 1, int(v * lv))]
            im.alpha_composite(s, (int(x) - s.size[0] // 2, int(y) - s.size[1] // 2))
    for (x, y, col, f, ph) in S["lights"]:
        v = 0.8 + 0.2 * math.sin(2 * math.pi * 0.35 * f * t + ph)
        s = S["light_lv"][col][min(lv - 1, int(v * lv))]
        im.alpha_composite(s, (int(x) - s.size[0] // 2, int(y) - s.size[1] // 2))
    if dust:
        dd = ImageDraw.Draw(im)
        for x, y, sz in dust:
            r = sz * H / 1080
            dd.ellipse([x - r, y - r, x + r, y + r], fill=(220, 232, 255, int(70 + 40 * sz)))
    txt = S["text_at"](t)
    for k, x, y, ang in crystals:
        src = S["reg"][k]
        if y + src.size[0] + src.size[1] < 0 or y - src.size[0] - src.size[1] > H:
            continue                                   # well off screen: don't bother turning it
        s = src.rotate(ang, resample=Image.BICUBIC, expand=True)
        px, py = int(x - s.size[0] / 2), int(y - s.size[1] / 2)
        if px > W or py > H or px + s.size[0] < 0 or py + s.size[1] < 0:
            continue
        im.alpha_composite(s, (max(px, 0), max(py, 0)), (max(-px, 0), max(-py, 0)))
    im.alpha_composite(S["ground"])
    if txt is not None:
        im.alpha_composite(txt, S["text_box"])         # the words in front of every crystal
    return im.convert("RGB").tobytes()


if __name__ == "__main__":
    main()
