"""Photo mode: turn an uploaded portrait into a blinking ASCII face.

Steps:
  1. Find the face (OpenCV, if installed) and crop a portrait around it.
  2. Find both eyes (OpenCV), or use manual boxes / a geometric estimate.
  3. For each blink frame, paint an eyelid over the eyes with skin colour
     sampled from just above each eye, plus a lash line.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

Box = Tuple[int, int, int, int]  # x, y, w, h

try:  # OpenCV is optional; without it we fall back to estimates.
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None
if cv2 is not None and not hasattr(cv2, "CascadeClassifier"):
    cv2 = None  # OpenCV 5+ has no Haar cascades; fall back to estimates


@dataclass
class Portrait:
    image: Image.Image          # cropped portrait
    eyes: List[Box]             # eye boxes in cropped-image coordinates
    face: Optional[Box]         # face box in cropped-image coordinates
    detected: bool              # True if eyes came from the detector


def _cascade(name: str):
    path = cv2.data.haarcascades + name
    c = cv2.CascadeClassifier(path)
    return None if c.empty() else c


def detect_face(img: Image.Image) -> Optional[Box]:
    if cv2 is None:
        return None
    gray = cv2.equalizeHist(np.asarray(img.convert("L")))
    c = _cascade("haarcascade_frontalface_default.xml")
    if c is None:
        return None
    min_side = max(40, min(img.size) // 8)
    faces = c.detectMultiScale(gray, 1.1, 5, minSize=(min_side, min_side))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return int(x), int(y), int(w), int(h)


def detect_eyes(img: Image.Image, face: Box) -> List[Box]:
    """Return [left_eye, right_eye] boxes, or [] if not found reliably."""
    if cv2 is None:
        return []
    fx, fy, fw, fh = face
    gray = cv2.equalizeHist(np.asarray(img.convert("L")))
    roi = gray[fy: fy + int(fh * 0.6), fx: fx + fw]
    found = []
    for name in ("haarcascade_eye.xml", "haarcascade_eye_tree_eyeglasses.xml"):
        c = _cascade(name)
        if c is None:
            continue
        eyes = c.detectMultiScale(roi, 1.05, 6, minSize=(fw // 10, fw // 10), maxSize=(fw // 2, fw // 2))
        found = [(int(x + fx), int(y + fy), int(w), int(h)) for x, y, w, h in eyes
                 if y + h / 2 > fh * 0.18]  # ignore eyebrows/forehead hits
        if len(found) >= 2:
            break
    if len(found) < 2:
        return []
    mid = fx + fw / 2
    left = [e for e in found if e[0] + e[2] / 2 < mid]
    right = [e for e in found if e[0] + e[2] / 2 >= mid]
    if not left or not right:
        return []
    pick = lambda es: max(es, key=lambda e: e[2] * e[3])
    return [pick(left), pick(right)]


def estimate_eyes(face: Box) -> List[Box]:
    """Typical eye positions inside a frontal face box."""
    fx, fy, fw, fh = face
    w, h = int(fw * 0.24), int(fh * 0.16)
    y = int(fy + fh * 0.30)
    return [(int(fx + fw * 0.30 - w / 2), y, w, h), (int(fx + fw * 0.70 - w / 2), y, w, h)]


def parse_eye_boxes(text: str) -> List[Box]:
    """Parse 'x,y,w,h;x,y,w,h' (pixel coordinates in the original photo)."""
    boxes = []
    for part in text.split(";"):
        nums = [int(float(v)) for v in part.split(",")]
        if len(nums) != 4 or nums[2] <= 0 or nums[3] <= 0:
            raise ValueError(f"Bad eye box '{part}'. Use x,y,w,h;x,y,w,h")
        boxes.append(tuple(nums))
    if len(boxes) != 2:
        raise ValueError("Give exactly two eye boxes: left;right")
    return sorted(boxes, key=lambda b: b[0])


def fade_background(img: Image.Image, face: Box) -> Image.Image:
    """Darken everything outside a soft oval around the head, so the face
    stands out on a dark terminal."""
    fx, fy, fw, fh = face
    cx, cy = fx + fw / 2, fy + fh * 0.5
    rx, ry = fw * 0.8, fh * 1.05
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(fw * 0.15))
    # Keep a dim copy of the background so the frame stays filled with characters.
    dim = Image.eval(img, lambda v: int(v * 0.22))
    return Image.composite(img, dim, mask)


def remove_background(img: Image.Image, face: Box) -> Image.Image:
    """Cut the person out of the background (OpenCV GrabCut), so the ASCII
    portrait floats on the terminal's dark background. Falls back to a soft
    oval fade when OpenCV isn't available or the cut-out looks wrong."""
    if cv2 is None:
        return fade_background(img, face)
    rgb = np.asarray(img)
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    H, W = bgr.shape[:2]
    fx, fy, fw, fh = face
    m = np.full((H, W), cv2.GC_PR_BGD, np.uint8)
    b = max(2, W // 40)
    m[:b, :] = cv2.GC_BGD; m[:, :b] = cv2.GC_BGD; m[:, -b:] = cv2.GC_BGD
    cv2.ellipse(m, (fx + fw // 2, fy + fh // 2 - fh // 8), (int(fw * 0.75), int(fh * 0.95)),
                0, 0, 360, cv2.GC_PR_FGD, -1)  # head and hair
    cv2.rectangle(m, (max(0, fx - fw // 2), fy + fh), (min(W, fx + fw + fw // 2), H),
                  cv2.GC_PR_FGD, -1)  # neck and shoulders
    cv2.ellipse(m, (fx + fw // 2, fy + fh // 2), (int(fw * 0.35), int(fh * 0.45)),
                0, 0, 360, cv2.GC_FGD, -1)  # centre of the face is surely her
    try:
        cv2.grabCut(bgr, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return fade_background(img, face)
    fg = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    share = fg.mean() / 255
    if share < 0.12 or share > 0.95:  # cut-out failed
        return fade_background(img, face)
    mask = Image.fromarray(fg).filter(ImageFilter.GaussianBlur(max(1.0, fw * 0.015)))
    return Image.composite(img, Image.new("RGB", img.size, (0, 0, 0)), mask)


def load_portrait(path: str, eyes: Optional[Sequence[Box]] = None,
                  crop: bool = True, max_side: int = 900,
                  keep_background: bool = False) -> Portrait:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    scale = min(1.0, max_side / max(img.size))
    if scale < 1.0:
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    manual = [tuple(int(v * scale) for v in b) for b in eyes] if eyes else None

    face = detect_face(img)
    if face is None and manual:
        (lx, ly, lw, lh), (rx, ry, rw, rh) = manual
        span = (rx + rw) - lx
        face = (int(lx - span * 0.35), int(ly - span * 0.6), int(span * 1.7), int(span * 2.1))
    if face is None:
        # Assume a centred head-and-shoulders photo.
        w, h = img.size
        face = (int(w * 0.25), int(h * 0.15), int(w * 0.5), int(h * 0.55))

    eye_boxes = list(manual) if manual else detect_eyes(img, face)
    detected = bool(eye_boxes) and not manual
    if not eye_boxes:
        eye_boxes = estimate_eyes(face)

    if crop:
        fx, fy, fw, fh = face
        # Portrait crop with room for hair and shoulders.
        x0 = max(0, int(fx - fw * 0.55)); x1 = min(img.width, int(fx + fw * 1.55))
        y0 = max(0, int(fy - fh * 0.55)); y1 = min(img.height, int(fy + fh * 1.6))
        img = img.crop((x0, y0, x1, y1))
        eye_boxes = [(x - x0, y - y0, w, h) for x, y, w, h in eye_boxes]
        face = (fx - x0, fy - y0, fw, fh)
    if not keep_background:
        img = remove_background(img, face)
    return Portrait(img, eye_boxes, face, detected)


def _almond(box: Box) -> Tuple[float, float, float, float]:
    """Centre and half-sizes of the visible eye opening inside an eye box."""
    x, y, w, h = box
    return x + w / 2, y + h * 0.52, w * 0.40, h * 0.22


def apply_blink(img: Image.Image, eyes: Sequence[Box], openness: float) -> Image.Image:
    """Paint eyelids over the eyes. openness: 1 = fully open, 0 = shut."""
    if openness >= 0.999:
        return img
    out = img.copy()
    arr = np.asarray(img).astype(np.float32)
    closure = 1.0 - max(0.0, min(1.0, openness))
    for box in eyes:
        cx, cy, a, b = _almond(box)
        # Skin colour from the eyelid area above the eye opening.
        sx0, sx1 = int(cx - a * 0.7), int(cx + a * 0.7)
        sy0, sy1 = int(cy - b * 2.4), int(cy - b * 1.3)
        patch = arr[max(0, sy0):max(1, sy1), max(0, sx0):max(1, sx1)].reshape(-1, 3)
        skin = np.median(patch, axis=0) if patch.size else np.array([220, 180, 160])
        lash = np.percentile(arr[int(cy - b):int(cy + b) + 1, int(cx - a):int(cx + a) + 1].reshape(-1, 3), 3, axis=0)

        xs = np.linspace(-a, a, 60)
        sq = np.sqrt(np.clip(1 - (xs / a) ** 2, 0, 1))
        top = cy - b * 1.15 * sq
        bottom = cy + b * 1.15 * sq
        lid = cy + b * 1.15 * sq * (2 * closure - 1)
        edge = lid
        if closure > 0.95:  # closed: cover the whole opening, lash line curves gently down
            lid = cy + b * 0.35 * sq
            edge = bottom + 1
        poly = [(cx + x, t) for x, t in zip(xs, top)] + [(cx + x, e) for x, e in zip(xs[::-1], edge[::-1])]

        mask = Image.new("L", img.size, 0)
        ImageDraw.Draw(mask).polygon(poly, fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(max(1.0, b * 0.15)))

        # Eyelid: skin colour, a touch darker toward the lid edge.
        lid_img = Image.new("RGB", img.size, tuple(int(v) for v in skin))
        shade = Image.new("L", img.size, 0)
        ImageDraw.Draw(shade).line([(cx + x, l) for x, l in zip(xs, lid)], fill=90, width=max(2, int(b * 0.9)))
        shade = shade.filter(ImageFilter.GaussianBlur(max(1.0, b * 0.4)))
        lid_img = Image.composite(Image.new("RGB", img.size, tuple(int(v * 0.8) for v in skin)), lid_img, shade)
        out.paste(lid_img, (0, 0), mask)

        if closure > 0.1:
            d = ImageDraw.Draw(out)
            d.line([(cx + x, l) for x, l in zip(xs, lid)], fill=tuple(int(v) for v in lash),
                   width=max(2, int(b * 0.28)), joint="curve")
    return out


def debug_image(p: Portrait) -> Image.Image:
    """The portrait with face/eye boxes drawn, to check detection."""
    img = p.image.copy()
    d = ImageDraw.Draw(img)
    if p.face:
        x, y, w, h = p.face
        d.rectangle((x, y, x + w, y + h), outline=(0, 200, 255), width=3)
    for x, y, w, h in p.eyes:
        d.rectangle((x, y, x + w, y + h), outline=(255, 60, 60), width=3)
        cx, cy, a, b = _almond((x, y, w, h))
        d.ellipse((cx - a, cy - b, cx + a, cy + b), outline=(60, 255, 60), width=2)
    return img
