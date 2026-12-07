#!/usr/bin/env python3
"""Render the Astral Age Sprint pilot: 60 s vertical video, 8 shots.

Procedural, deterministic, offline. Every frame is a pure function of its
time index: precomputed nebula backgrounds per shot plus per-frame vector
drawing (PIL) of a hooded traveller, chrome geometry, sigils and starlight.
Audio is a synthesized synth-pad chord progression (numpy -> WAV).
Frames are piped as raw RGB to ffmpeg, which upscales to 1080x1920 and
encodes H.264 + AAC. No borrowed footage, art, music or samples.
"""
import hashlib
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 540, 960
FPS = 24
DUR = 60.0
NFRAMES = int(FPS * DUR)
SHOTS = 8
SHOT_LEN = DUR / SHOTS
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video.mp4")
AUDIO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio.wav")

# ---- palettes: (sky top, sky bottom, nebula blobs [(x, y, r, rgb, strength)]) ----
PALETTES = [
    # 1 opening: magenta / teal nebula, ringed planet
    ((26, 6, 52), (74, 10, 66),
     [(0.30, 0.30, 0.55, (214, 51, 132), 0.85), (0.78, 0.62, 0.45, (45, 190, 178), 0.7),
      (0.55, 0.15, 0.35, (150, 80, 220), 0.6)]),
    # 2 crystal canyon: rose sky
    ((58, 14, 60), (16, 22, 58),
     [(0.50, 0.18, 0.5, (235, 110, 150), 0.8), (0.15, 0.55, 0.4, (120, 90, 200), 0.55),
      (0.85, 0.75, 0.4, (70, 180, 190), 0.5)]),
    # 3 sigil gate: gold / teal
    ((40, 26, 8), (10, 40, 52),
     [(0.50, 0.35, 0.5, (240, 180, 60), 0.8), (0.80, 0.70, 0.4, (40, 190, 170), 0.6),
      (0.20, 0.20, 0.35, (200, 120, 60), 0.5)]),
    # 4 chrome geometry: violet / magenta horizon
    ((12, 8, 44), (88, 16, 78),
     [(0.50, 0.22, 0.55, (170, 70, 220), 0.8), (0.85, 0.55, 0.4, (240, 60, 140), 0.6),
      (0.15, 0.70, 0.4, (60, 200, 200), 0.55)]),
    # 5 meteor shower: deep indigo, bright streaks
    ((8, 8, 40), (52, 12, 74),
     [(0.30, 0.25, 0.5, (150, 90, 230), 0.75), (0.75, 0.45, 0.45, (230, 90, 150), 0.65),
      (0.55, 0.80, 0.4, (60, 170, 220), 0.5)]),
    # 6 nebula sea: teal / violet mist
    ((10, 34, 56), (70, 18, 84),
     [(0.45, 0.55, 0.55, (50, 200, 190), 0.8), (0.80, 0.30, 0.4, (200, 80, 200), 0.6),
      (0.20, 0.80, 0.4, (120, 110, 240), 0.55)]),
    # 7 spiral stair: gold-white light
    ((48, 32, 10), (20, 18, 50),
     [(0.50, 0.18, 0.5, (250, 210, 110), 0.85), (0.80, 0.60, 0.4, (200, 120, 220), 0.55),
      (0.20, 0.75, 0.4, (90, 160, 220), 0.5)]),
    # 8 bookend: magenta / teal, like shot 1 but brighter crown light
    ((30, 8, 56), (80, 14, 70),
     [(0.32, 0.28, 0.55, (220, 60, 140), 0.85), (0.76, 0.60, 0.45, (50, 195, 180), 0.7),
      (0.55, 0.12, 0.35, (160, 90, 230), 0.65)]),
]


def make_base(shot):
    """Precompute one shot's static nebula background as a PIL image."""
    top, bot, blobs = PALETTES[shot]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    yn = yy / H
    img = np.zeros((H, W, 3), np.float32)
    for c in range(3):
        img[:, :, c] = top[c] + (bot[c] - top[c]) * yn
    for (bx, by, br, rgb, strength) in blobs:
        dx = (xx / W - bx) / br
        dy = (yy / H - by) / (br * 1.35)
        g = np.exp(-(dx * dx + dy * dy) * 2.2) * strength
        for c in range(3):
            img[:, :, c] += g * rgb[c]
    # vignette: darken corners
    vx = (xx / W - 0.5) ** 2 + (yy / H - 0.5) ** 2
    img *= (1.0 - 0.35 * np.clip(vx * 2.2, 0, 1))[:, :, None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")


def make_stars(shot, n=150):
    rng = np.random.default_rng(1000 + shot * 77)
    xs = rng.uniform(0, W, n)
    ys = rng.uniform(0, H * 0.9, n)
    r = rng.uniform(0.6, 2.4, n)
    ph = rng.uniform(0, 6.28, n)
    sp = rng.uniform(0.6, 2.4, n)
    return xs, ys, r, ph, sp


BASES = [make_base(s) for s in range(SHOTS)]
STARS = [make_stars(s) for s in range(SHOTS)]


def glow_layer(img):
    return Image.new("RGBA", img.size, (0, 0, 0, 0))


def sigil_ring(d, glow, cx, cy, r, color, lw=4, ticks=24):
    """Concentric glowing ring with radial ticks, drawn flat (ellipse)."""
    gd = ImageDraw.Draw(glow)
    for rr, a in ((r, 200), (r * 0.78, 140), (r * 0.55, 90)):
        gd.ellipse([cx - rr, cy - rr * 0.32, cx + rr, cy + rr * 0.32],
                   outline=color + (a,), width=lw)
    for k in range(ticks):
        ang = 2 * math.pi * k / ticks
        x1 = cx + math.cos(ang) * r * 0.86
        y1 = cy + math.sin(ang) * r * 0.86 * 0.32
        x2 = cx + math.cos(ang) * r * 0.98
        y2 = cy + math.sin(ang) * r * 0.98 * 0.32
        gd.line([x1, y1, x2, y2], fill=color + (170,), width=3)
    d.ellipse([cx - r, cy - r * 0.32, cx + r, cy + r * 0.32],
              outline=color + (255,), width=3)
    d.ellipse([cx - r * 0.78, cy - r * 0.78 * 0.32, cx + r * 0.78, cy + r * 0.78 * 0.32],
              outline=color + (220,), width=2)


def draw_traveller(img, d, glow, cx, feet_y, h, cloak=(38, 20, 66),
                   rim=(255, 120, 200), facing=0, arm_up=False, crown=False):
    """Hooded traveller, back view. h = figure height in px. facing: -1/0/1
    turns the hood slightly; arm_up raises one arm; crown adds a sigil crown."""
    gd = ImageDraw.Draw(glow)
    s = h / 520.0
    shoulder_y = feet_y - h * 0.82
    hip_y = feet_y - h * 0.42
    # glow halo behind figure
    gd.ellipse([cx - h * 0.42, shoulder_y - h * 0.22, cx + h * 0.42, feet_y + h * 0.05],
               fill=(rim[0], rim[1], rim[2], 60))
    # cloak body: shoulders -> wavy hem
    hem_wave = 10 * s
    body = [(cx - 62 * s, shoulder_y + 18 * s), (cx + 62 * s, shoulder_y + 18 * s),
            (cx + 96 * s, hip_y), (cx + 118 * s, feet_y - 26 * s),
            (cx + 70 * s, feet_y - 6 * s + hem_wave), (cx + 20 * s, feet_y - 14 * s),
            (cx - 25 * s, feet_y - 4 * s), (cx - 80 * s, feet_y - 10 * s - hem_wave),
            (cx - 116 * s, feet_y - 26 * s), (cx - 94 * s, hip_y)]
    d.polygon(body, fill=cloak)
    gd.polygon(body, outline=(rim[0], rim[1], rim[2], 130), width=3)
    # soft inner shading: lighter spine down the cloak for dimension
    spine = [(cx - 26 * s, shoulder_y + 24 * s), (cx + 26 * s, shoulder_y + 24 * s),
             (cx + 44 * s, feet_y - 30 * s), (cx - 44 * s, feet_y - 30 * s)]
    d.polygon(spine, fill=(cloak[0] + 26, cloak[1] + 18, cloak[2] + 42))
    # hem glow line
    d.line([(cx - 116 * s, feet_y - 26 * s), (cx - 80 * s, feet_y - 10 * s - hem_wave),
            (cx - 25 * s, feet_y - 4 * s), (cx + 20 * s, feet_y - 14 * s),
            (cx + 70 * s, feet_y - 6 * s + hem_wave), (cx + 118 * s, feet_y - 26 * s)],
           fill=rim, width=max(2, int(3 * s)))
    # rim light on one side
    d.line([(cx + 62 * s, shoulder_y + 18 * s), (cx + 96 * s, hip_y),
            (cx + 118 * s, feet_y - 26 * s)], fill=rim, width=max(2, int(4 * s)))
    # hood: circle + pointed tip, face in shadow
    hx = cx + facing * 14 * s
    hy = shoulder_y - 6 * s
    hr = 52 * s
    d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr * 0.9], fill=(30, 16, 54))
    d.polygon([(hx - hr * 0.9, hy - hr * 0.2), (hx + facing * 10 * s, hy - hr * 1.55),
               (hx + hr * 0.85, hy - hr * 0.1)], fill=(30, 16, 54))
    d.ellipse([hx - hr * 0.62, hy - hr * 0.45, hx + hr * 0.62, hy + hr * 0.55],
              fill=(8, 4, 18))
    # faint star-glint eyes when facing the camera (shot 8)
    if facing != 0:
        for ex in (-1, 1):
            d.ellipse([hx + ex * 18 * s - 3, hy - 2, hx + ex * 18 * s + 3, hy + 4],
                      fill=(190, 240, 255))
    # raised arm reaching toward the gate (shot 3)
    if arm_up:
        ax = cx + 78 * s
        d.line([cx + 50 * s, shoulder_y + 40 * s, ax, shoulder_y - 62 * s],
               fill=cloak, width=max(6, int(20 * s)))
        d.ellipse([ax - 12 * s, shoulder_y - 78 * s, ax + 12 * s, shoulder_y - 54 * s],
                  fill=(255, 220, 150))
        gd.ellipse([ax - 26 * s, shoulder_y - 92 * s, ax + 26 * s, shoulder_y - 40 * s],
                   fill=(255, 210, 120, 120))
    # sigil crown (shot 8)
    if crown:
        cy0 = hy - hr * 1.5
        gd.ellipse([hx - 46 * s, cy0 - 46 * s, hx + 46 * s, cy0 + 46 * s],
                   outline=(255, 215, 130, 200), width=4)
        for k in range(7):
            ang = math.pi * (0.15 + 0.7 * k / 6)
            x1 = hx + math.cos(ang) * 46 * s
            y1 = cy0 - math.sin(ang) * 46 * s
            x2 = hx + math.cos(ang) * 66 * s
            y2 = cy0 - math.sin(ang) * 66 * s
            gd.line([x1, y1, x2, y2], fill=(255, 220, 140, 220), width=3)


def draw_planet(d, glow, cx, cy, r, hue=(235, 120, 180)):
    gd = ImageDraw.Draw(glow)
    gd.ellipse([cx - r * 1.7, cy - r * 0.55, cx + r * 1.7, cy + r * 0.55],
               outline=(200, 220, 235, 150), width=10)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=hue)
    d.ellipse([cx - r * 0.7, cy - r * 0.7, cx + r * 0.5, cy + r * 0.1],
              fill=(255, 180, 210))
    d.ellipse([cx - r * 1.7, cy - r * 0.55, cx + r * 1.7, cy + r * 0.55],
              outline=(225, 235, 245, 255), width=5)
    d.arc([cx - r * 1.7, cy - r * 0.55, cx + r * 1.7, cy + r * 0.55],
          start=15, end=165, fill=(240, 245, 250), width=5)


def draw_crystal(d, glow, x, base_y, w, hgt, tint=(150, 200, 230)):
    gd = ImageDraw.Draw(glow)
    pts = [(x - w / 2, base_y), (x - w * 0.28, base_y - hgt * 0.72),
           (x, base_y - hgt), (x + w * 0.3, base_y - hgt * 0.66), (x + w / 2, base_y)]
    d.polygon(pts, fill=(tint[0] // 2, tint[1] // 2, tint[2] // 2 + 30))
    d.polygon([(x - w * 0.28, base_y - hgt * 0.72), (x, base_y - hgt),
               (x + w * 0.3, base_y - hgt * 0.66), (x + w * 0.1, base_y)],
              fill=tint)
    d.line(pts + [pts[0]], fill=(230, 245, 255), width=2)
    gd.line([(x, base_y - hgt), (x, base_y)], fill=(255, 255, 255, 90), width=3)


def draw_comet(d, glow, x, y, length, angle, bright=255):
    gd = ImageDraw.Draw(glow)
    dx, dy = math.cos(angle), math.sin(angle)
    for k in range(12):
        f = k / 12
        px, py = x - dx * length * f, y - dy * length * f
        a = int(bright * (1 - f) * 0.9)
        r = max(1, int(5 * (1 - f) + 1))
        gd.ellipse([px - r, py - r, px + r, py + r], fill=(255, 240, 200, a))
    d.line([x, y, x - dx * length, y - dy * length], fill=(255, 244, 214), width=3)


def draw_stars(img, d, shot, t):
    xs, ys, r, ph, sp = STARS[shot]
    drift = (math.sin(t * 0.12 + shot) * 6, math.cos(t * 0.09 + shot) * 4)
    for i in range(len(xs)):
        a = 0.55 + 0.45 * math.sin(t * sp[i] + ph[i])
        v = int(140 + 115 * a)
        x = (xs[i] + drift[0]) % W
        y = (ys[i] + drift[1]) % H
        d.ellipse([x - r[i], y - r[i], x + r[i], y + r[i]], fill=(v, v, min(255, v + 20)))


def render_frame(fi):
    """One frame as a pure function of its index. Returns PIL RGB image."""
    t = fi / FPS
    shot = min(SHOTS - 1, int(t // SHOT_LEN))
    u = (t - shot * SHOT_LEN) / SHOT_LEN  # 0..1 within shot
    img = BASES[shot].copy()
    glow = glow_layer(img)
    d = ImageDraw.Draw(img, "RGBA")
    draw_stars(img, d, shot, t)
    bob = math.sin(t * 1.4) * 5
    sway = math.sin(t * 0.7) * 8

    if shot == 0:  # opening: traveller large, planet + sigil ring
        draw_planet(d, glow, 400 + sway, 205, 105)
        sigil_ring(d, glow, W // 2, 905, 190, (255, 90, 190))
        draw_traveller(img, d, glow, W // 2 + sway, 900 + bob, 540,
                       rim=(255, 120, 200))
    elif shot == 1:  # crystal canyon
        for (x, w, hgt, tint) in [(60, 150, 560, (140, 190, 230)),
                                  (170, 110, 430, (170, 200, 240)),
                                  (470, 170, 620, (150, 200, 235)),
                                  (520, 90, 380, (180, 210, 245))]:
            draw_crystal(d, glow, x, 960, w, hgt, tint)
        for k in range(5):  # floating shards
            fx = 120 + k * 85 + math.sin(t * 0.8 + k * 2) * 14
            fy = 300 + k * 90 + math.cos(t * 0.6 + k) * 10
            draw_crystal(d, glow, fx, fy + 60, 34, 70, (200, 220, 250))
        sigil_ring(d, glow, W // 2, 940, 110, (120, 220, 230))
        draw_traveller(img, d, glow, W // 2 + sway, 920 + bob, 210,
                       rim=(140, 220, 235))
    elif shot == 2:  # sigil gate
        gd = ImageDraw.Draw(glow)
        cx, cy, r = W // 2, 430, 265
        gd.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 200, 90, 170), width=10)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 215, 120), width=5)
        d.ellipse([cx - r * 0.8, cy - r * 0.8, cx + r * 0.8, cy + r * 0.8],
                  outline=(255, 220, 140), width=3)
        for k in range(16):  # gate runes
            ang = 2 * math.pi * k / 16 + t * 0.05
            x1 = cx + math.cos(ang) * r * 0.9
            y1 = cy + math.sin(ang) * r * 0.9
            d.ellipse([x1 - 5, y1 - 5, x1 + 5, y1 + 5], fill=(255, 225, 150))
        gd.ellipse([cx - r * 0.55, cy - r * 0.55, cx + r * 0.55, cy + r * 0.55],
                   fill=(255, 200, 90, 45))
        sigil_ring(d, glow, W // 2, 930, 130, (255, 200, 100))
        draw_traveller(img, d, glow, W // 2 + sway, 915 + bob, 250,
                       rim=(255, 205, 110), arm_up=True)
    elif shot == 3:  # chrome geometry
        gd = ImageDraw.Draw(glow)
        # reflective floor
        for yy in range(640, H, 4):
            a = int(26 * (1 - (yy - 640) / 320))
            d.line([0, yy, W, yy], fill=(190, 90, 190, a))
        # floating torus
        cx, cy = W // 2 + sway, 330
        gd.ellipse([cx - 190, cy - 70, cx + 190, cy + 70], outline=(200, 220, 240, 160), width=22)
        d.ellipse([cx - 190, cy - 70, cx + 190, cy + 70], outline=(235, 240, 250), width=8)
        d.ellipse([cx - 130, cy - 46, cx + 130, cy + 46], outline=(120, 60, 140), width=6)
        # chrome pyramid
        px, py = 400, 620
        d.polygon([(px, py - 150), (px - 120, py + 40), (px + 120, py + 40)], fill=(90, 90, 130))
        d.polygon([(px, py - 150), (px, py + 40), (px + 120, py + 40)], fill=(200, 205, 230))
        d.line([(px, py - 150), (px - 120, py + 40), (px + 120, py + 40), (px, py - 150)],
               fill=(240, 245, 255), width=3)
        # small floating chrome spheres
        for k in range(4):
            sx = 90 + k * 120 + math.sin(t * 0.9 + k * 1.7) * 10
            sy = 180 + (k % 2) * 120 + math.cos(t * 0.7 + k) * 8
            d.ellipse([sx - 16, sy - 16, sx + 16, sy + 16], fill=(210, 215, 235))
            d.ellipse([sx - 8, sy - 10, sx + 4, sy + 2], fill=(255, 255, 255))
        sigil_ring(d, glow, W // 2, 940, 120, (255, 90, 200))
        draw_traveller(img, d, glow, 150 + sway, 925 + bob, 215, rim=(255, 110, 210))
    elif shot == 4:  # meteor shower
        for k in range(9):
            mx = (60 + k * 55 + t * 26) % 640 - 50
            my = 60 + (k * 97) % 420 + t * 34 % 120
            draw_comet(d, glow, mx, my, 150 + (k % 3) * 60, math.radians(38))
        # big moon
        d.ellipse([380, 90, 500, 210], fill=(250, 240, 210))
        d.ellipse([400, 110, 440, 150], fill=(235, 220, 190))
        sigil_ring(d, glow, W // 2, 935, 115, (255, 190, 120))
        draw_traveller(img, d, glow, W // 2 + sway, 920 + bob, 300,
                       cloak=(30, 18, 60), rim=(255, 200, 130))
    elif shot == 5:  # nebula sea
        gd = ImageDraw.Draw(glow)
        for k in range(6):  # glowing orbs
            ox = 70 + k * 82 + math.sin(t * 0.5 + k * 1.3) * 16
            oy = 420 + (k % 3) * 130 + math.cos(t * 0.4 + k) * 12
            r = 22 + (k % 3) * 9
            gd.ellipse([ox - r * 2, oy - r * 2, ox + r * 2, oy + r * 2],
                       fill=(90, 220, 210, 70))
            d.ellipse([ox - r, oy - r, ox + r, oy + r], fill=(160, 240, 225))
            d.ellipse([ox - r * 0.4, oy - r * 0.5, ox + r * 0.2, oy], fill=(255, 255, 255))
        # mist band over the traveller's legs
        for k in range(5):
            my = 830 + k * 22
            d.ellipse([-40 + k * 20, my, W - k * 15, my + 46],
                      fill=(120, 220, 210, 60))
        sigil_ring(d, glow, W // 2, 935, 120, (90, 230, 210))
        draw_traveller(img, d, glow, W // 2 + sway, 905 + bob, 280,
                       rim=(110, 235, 215))
    elif shot == 6:  # spiral stair to a bright star
        gd = ImageDraw.Draw(glow)
        sx0, sy0 = W // 2, 880
        # bright star at top
        star_y = 170
        for rr, a in ((120, 60), (70, 110), (34, 200)):
            gd.ellipse([W // 2 - rr, star_y - rr, W // 2 + rr, star_y + rr],
                       fill=(255, 230, 150, a))
        d.ellipse([W // 2 - 26, star_y - 26, W // 2 + 26, star_y + 26],
                  fill=(255, 246, 220))
        # ascending steps
        for k in range(9):
            f = k / 8
            y = sy0 - f * 620
            wdt = 200 - f * 120
            x = W // 2 + math.sin(f * 5.2 + t * 0.15) * 55 * (1 - f * 0.5)
            d.polygon([(x - wdt / 2, y), (x + wdt / 2, y),
                       (x + wdt / 2 - 12, y + 22), (x - wdt / 2 - 12, y + 22)],
                      fill=(200 + int(40 * f), 200 + int(30 * f), 225))
            d.line([(x - wdt / 2, y), (x + wdt / 2, y)], fill=(255, 245, 220), width=2)
        draw_traveller(img, d, glow, W // 2 + math.sin(0.9 * 5.2) * 20 + sway,
                       640 + bob, 190, rim=(255, 220, 150))
    else:  # shot 8: bookend of shot 1, crown + constellation figure
        draw_planet(d, glow, 400 + sway, 205, 105)
        # constellation shaped like the traveller, upper right sky
        pts = [(430, 300), (470, 250), (500, 300), (480, 380), (520, 460),
               (460, 520), (420, 430), (400, 360)]
        for i in range(len(pts) - 1):
            d.line([pts[i], pts[i + 1]], fill=(190, 230, 255), width=2)
        for (px, py) in pts:
            d.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(220, 240, 255))
            gd = ImageDraw.Draw(glow)
            gd.ellipse([px - 14, py - 14, px + 14, py + 14], fill=(170, 210, 255, 90))
        sigil_ring(d, glow, W // 2, 905, 190, (255, 110, 200))
        draw_traveller(img, d, glow, W // 2 + sway, 900 + bob, 540,
                       rim=(255, 140, 210), facing=1, crown=True)
    # composite glow (blurred) under the sharp drawing
    glow_blur = glow.filter(ImageFilter.GaussianBlur(6))
    img = Image.alpha_composite(img.convert("RGBA"), glow_blur)
    # letterbox-safe subtle top gradient for postability (no text)
    return img.convert("RGB")


def make_audio():
    """60 s stereo synth-pad WAV: one slow chord per shot + shimmer."""
    sr = 44100
    n = int(sr * DUR)
    t = np.arange(n) / sr
    roots = [110.0, 87.31, 130.81, 98.0, 82.41, 73.42, 110.0, 164.81]
    sig = np.zeros(n)
    for s in range(SHOTS):
        a = int(s * SHOT_LEN * sr)
        b = int(min(n, (s + 1) * SHOT_LEN * sr))
        tt = t[a:b] - t[a]
        env = np.minimum(1.0, tt / 1.5) * np.minimum(1.0, (tt[-1] - tt + 0.001) / 1.5 + 0.001)
        env = np.clip(env, 0, 1)
        root = roots[s]
        chord = np.zeros(b - a)
        for mult, amp in ((1.0, 0.30), (1.189, 0.20), (1.498, 0.24),
                          (2.0, 0.16), (2.996, 0.08)):
            chord += amp * np.sin(2 * np.pi * root * mult * tt)
        # slow shimmer, higher register, tremolo
        shim = 0.05 * np.sin(2 * np.pi * root * 8 * tt) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.35 * tt))
        sig[a:b] += env * (chord + shim)
    # low warm bass drone
    sig += 0.10 * np.sin(2 * np.pi * 55 * t)
    sig *= np.minimum(1.0, t / 2.0) * np.minimum(1.0, (DUR - t) / 2.0)
    sig = np.clip(sig / np.max(np.abs(sig)) * 0.75, -1, 1)
    stereo = np.stack([sig, sig], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    import wave
    with wave.open(AUDIO, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return AUDIO


def main():
    limit = int(os.environ.get("FRAME_LIMIT", str(NFRAMES)))
    make_audio()
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-",
           "-i", AUDIO,
           "-vf", "scale=1080:1920:flags=lanczos",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-preset", "medium", "-r", str(FPS),
           "-c:a", "aac", "-b:a", "160k",
           "-shortest", OUT]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(limit):
        frame = render_frame(fi)
        try:
            proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            break
        if fi % 240 == 0:
            print(f"frame {fi}/{limit}", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        sys.exit(f"ffmpeg failed rc={proc.returncode}")
    h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    print("wrote", OUT, "sha256", h)


if __name__ == "__main__":
    main()
