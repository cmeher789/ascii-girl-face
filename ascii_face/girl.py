"""Draw a stylised girl's portrait with eyes that can open and close.

The portrait is drawn as a normal picture first (with Pillow), then the
renderer converts it to ASCII. Drawing at high resolution and shrinking
gives much smoother ASCII than placing characters by hand.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

W, H = 600, 760

BG = (0, 0, 0)
SKIN = (250, 214, 190)
SKIN_SHADE = (205, 150, 128)
HAIR = (92, 52, 34)
HAIR_LIGHT = (150, 92, 58)
HAIR_DARK = (40, 22, 16)
BROW = (80, 45, 30)
LASH = (25, 15, 12)
IRIS = (95, 130, 70)      # hazel green
IRIS_DARK = (45, 65, 35)
LIPS = (215, 85, 105)
LIPS_DARK = (150, 45, 65)
BLUSH = (255, 150, 150)
TOP = (230, 110, 150)     # clothing

FACE_CX, FACE_CY = 300, 370
FACE_A, FACE_B = 148, 200
EYE_Y = 352
EYES = ((236, EYE_Y), (364, EYE_Y))
EYE_W, EYE_H = 88, 50


def _face_polygon(scale: float = 1.0):
    pts = []
    for i in range(180):
        t = 2 * math.pi * i / 180
        s = math.sin(t)
        taper = 1 - 0.38 * max(0.0, s) ** 2.2  # narrower toward the chin
        pts.append((FACE_CX + FACE_A * scale * math.cos(t) * taper,
                    FACE_CY + FACE_B * scale * s))
    return pts


def _clipped_strands(img: Image.Image, shape, x0, x1, y0, y1, color, n, sway, width=3, seed=1):
    """Draw hair strands, kept inside the polygon `shape`."""
    layer = img.copy()
    _strands(ImageDraw.Draw(layer), x0, x1, y0, y1, color, n, sway, width, seed)
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).polygon(shape, fill=255)
    img.paste(layer, (0, 0), mask)


def _smooth_curve(points, n=120):
    """Catmull-Rom style smoothing through control points."""
    pts = np.array(points, dtype=float)
    pts = np.vstack([pts[0], pts, pts[-1]])
    out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for t in np.linspace(0, 1, max(2, n // (len(points) - 1)), endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(pts[-2])
    return [tuple(p) for p in out]


def _strands(draw: ImageDraw.ImageDraw, x0, x1, y0, y1, color, n, sway, width=3, seed=1):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        x = rng.uniform(x0, x1)
        ph = rng.uniform(0, math.pi * 2)
        amp = rng.uniform(0.5, 1.0) * sway
        pts = [(x + amp * math.sin(ph + (y - y0) / 70.0), y)
               for y in np.linspace(y0 + rng.uniform(0, 40), y1 - rng.uniform(0, 60), 24)]
        draw.line(pts, fill=color, width=width, joint="curve")


@lru_cache(maxsize=1)
def _base() -> Image.Image:
    """Everything except the eyes (they change every frame)."""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # Long hair behind the head, falling past the shoulders.
    back = _smooth_curve([(100, 740), (95, 560), (115, 360), (160, 190), (300, 112),
                          (440, 190), (485, 360), (505, 560), (500, 740)])
    d.polygon(back, fill=HAIR)
    _clipped_strands(img, back, 90, 510, 150, 760, HAIR_DARK, 40, 10, 3, seed=2)
    _clipped_strands(img, back, 90, 510, 150, 760, HAIR_LIGHT, 22, 10, 2, seed=3)
    d = ImageDraw.Draw(img)

    # Shoulders and top.
    d.ellipse((60, 640, 540, 1000), fill=TOP)
    d.polygon([(220, 650), (300, 720), (380, 650)], fill=SKIN_SHADE)  # neckline

    # Neck with a shadow under the chin.
    d.rectangle((262, 500, 338, 680), fill=SKIN)
    d.chord((262, 470, 338, 600), 0, 180, fill=SKIN_SHADE)

    # Ears.
    d.ellipse((140, 330, 172, 400), fill=SKIN_SHADE)
    d.ellipse((428, 330, 460, 400), fill=SKIN_SHADE)

    # Face, with soft shading toward the edges so the ASCII has depth.
    face_mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(face_mask).polygon(_face_polygon(), fill=255)
    shade = face_mask.filter(ImageFilter.GaussianBlur(38))
    skin = Image.composite(Image.new("RGB", (W, H), SKIN),
                           Image.new("RGB", (W, H), SKIN_SHADE), shade)
    img.paste(skin, (0, 0), face_mask)
    d = ImageDraw.Draw(img)

    # Blush on the cheeks.
    blush = Image.new("L", (W, H), 0)
    bd = ImageDraw.Draw(blush)
    bd.ellipse((195, 400, 265, 440), fill=120)
    bd.ellipse((335, 400, 405, 440), fill=120)
    blush = ImageChops.multiply(blush.filter(ImageFilter.GaussianBlur(14)), face_mask)
    img.paste(Image.new("RGB", (W, H), BLUSH), (0, 0), blush)
    d = ImageDraw.Draw(img)

    # Eyebrows: thin, gently arched.
    for cx, flip in ((236, 1), (364, -1)):
        pts = [(cx + flip * (-40 + 80 * t), 300 - 14 * math.sin(math.pi * (0.25 + 0.75 * t)) + 4 * t)
               for t in np.linspace(0, 1, 20)]
        d.line(pts, fill=BROW, width=8, joint="curve")

    # Nose: a soft shadow line and nostrils.
    d.line([(306, 365), (310, 410), (302, 428)], fill=SKIN_SHADE, width=4, joint="curve")
    d.ellipse((284, 424, 296, 432), fill=SKIN_SHADE)
    d.ellipse((306, 424, 318, 432), fill=SKIN_SHADE)

    # Lips with a cupid's bow.
    upper = [(256, 478), (275, 468), (292, 462), (300, 467), (308, 462), (325, 468), (344, 478),
             (320, 482), (300, 484), (280, 482)]
    lower = [(256, 478), (280, 482), (300, 484), (320, 482), (344, 478),
             (332, 494), (300, 503), (268, 494)]
    d.polygon(lower, fill=LIPS)
    d.polygon(upper, fill=LIPS_DARK)
    d.line([(256, 478), (280, 482), (300, 484), (320, 482), (344, 478)], fill=(110, 30, 45), width=3)
    d.ellipse((286, 488, 314, 496), fill=(240, 140, 155))  # highlight

    # Hair on top of the head and a soft, side-swept fringe.
    crown = _smooth_curve([(142, 360), (150, 230), (200, 150), (300, 118), (400, 150), (450, 230), (458, 360)])
    fringe = _smooth_curve([(458, 360), (440, 290), (405, 245), (350, 228), (300, 240),
                            (250, 262), (205, 290), (175, 330), (142, 360)])
    bangs = crown + fringe
    d.polygon(bangs, fill=HAIR)
    _clipped_strands(img, bangs, 160, 440, 120, 340, HAIR_LIGHT, 16, 25, 2, seed=5)
    _clipped_strands(img, bangs, 160, 440, 120, 340, HAIR_DARK, 10, 25, 2, seed=6)
    d = ImageDraw.Draw(img)
    # Side locks framing the face.
    left = _smooth_curve([(145, 300), (172, 380), (180, 480), (200, 580), (160, 660), (118, 560), (122, 400), (145, 300)])
    right = [(600 - x, y) for x, y in left]
    for lock, seed in ((left, 7), (right, 8)):
        d.polygon(lock, fill=HAIR)
        _clipped_strands(img, lock, 110, 490, 280, 660, HAIR_DARK, 30, 6, 2, seed=seed)
        d = ImageDraw.Draw(img)
    return img


def _draw_eye(img: Image.Image, cx: float, cy: float, openness: float, mirror: bool) -> None:
    d = ImageDraw.Draw(img)
    hw = EYE_W / 2
    xs = np.linspace(-hw, hw, 40)
    # Almond shape: upper lid arches more than the lower one; outer corner tilts up.
    tilt = (-1 if mirror else 1) * 0.08
    upper = [(cx + x, cy - openness * EYE_H * 0.62 * (1 - (x / hw) ** 2) ** 0.8 + tilt * x) for x in xs]
    lower = [(cx + x, cy + openness * EYE_H * 0.38 * (1 - (x / hw) ** 2) ** 1.1 + tilt * x) for x in xs]

    # Soft eyelid shadow above the eye.
    lid = [(cx + x, cy - (EYE_H * 0.62 + 10) * (1 - (x / hw) ** 2) ** 0.7 + tilt * x) for x in xs]
    d.line(lid, fill=SKIN_SHADE, width=3, joint="curve")

    if openness > 0.05:
        mask = Image.new("L", img.size, 0)
        ImageDraw.Draw(mask).polygon(upper + lower[::-1], fill=255)
        eye = Image.new("RGB", img.size, (245, 245, 245))
        ed = ImageDraw.Draw(eye)
        r = EYE_H * 0.46
        ix, iy = cx + (3 if mirror else -3), cy - 2
        ed.ellipse((ix - r, iy - r, ix + r, iy + r), fill=IRIS_DARK)
        ed.ellipse((ix - r * 0.8, iy - r * 0.8, ix + r * 0.8, iy + r * 0.8), fill=IRIS)
        ed.ellipse((ix - r * 0.42, iy - r * 0.42, ix + r * 0.42, iy + r * 0.42), fill=(10, 8, 8))
        ed.ellipse((ix - r * 0.55, iy - r * 0.6, ix - r * 0.15, iy - r * 0.2), fill=(255, 255, 255))
        img.paste(eye, (0, 0), mask)
        d = ImageDraw.Draw(img)
        line = upper
        d.line(lower, fill=(170, 110, 95), width=2, joint="curve")
    else:
        # Closed: a gentle downward curve.
        line = [(cx + x, cy + 6 * (1 - (x / hw) ** 2) + tilt * x) for x in xs]

    # Upper lash line, thick at the outer corner.
    d.line(line, fill=LASH, width=6, joint="curve")
    outer = line[-1] if not mirror else line[0]
    sign = 1 if not mirror else -1
    # Little flicked lashes at the outer corner.
    for k, (dx, dy) in enumerate(((14, -10), (12, -16), (6, -18))):
        base = line[-1 - k * 3] if not mirror else line[k * 3]
        if openness <= 0.05:
            dy = -dy * 0.6  # lashes point down when the eye is shut
        d.line([base, (base[0] + sign * dx, base[1] + dy)], fill=LASH, width=3)
    d.line([outer, (outer[0] + sign * 12, outer[1] - 6)], fill=LASH, width=4)


def girl_face(openness: float = 1.0) -> Image.Image:
    """Return the portrait with eyes open by `openness` (0 = shut, 1 = open)."""
    img = _base().copy()
    _draw_eye(img, *EYES[0], openness=openness, mirror=True)
    _draw_eye(img, *EYES[1], openness=openness, mirror=False)
    return img
