"""Turn RGB images into ASCII frames and play them in the terminal."""
from __future__ import annotations

import os
import random
import shutil
import sys
import time
from typing import Callable, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Sparse -> dense. On a dark terminal, bright pixels get dense characters.
RAMP_DETAILED = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
RAMP_SIMPLE = " .:-=+*#%@"
RAMP_SMOOTH = " .'`,:;-~=+*ox#%&8B@"

# Terminal cells are roughly twice as tall as they are wide.
CHAR_ASPECT = 0.5


class Frame:
    """One ASCII frame: a grid of characters plus the colour of each cell."""

    def __init__(self, chars: np.ndarray, colors: np.ndarray):
        self.chars = chars  # (rows, cols) array of single-char strings
        self.colors = colors  # (rows, cols, 3) uint8

    def to_text(self) -> str:
        return "\n".join("".join(row) for row in self.chars)

    def to_ansi(self) -> str:
        lines = []
        for r in range(self.chars.shape[0]):
            parts = []
            last = None
            for c in range(self.chars.shape[1]):
                ch = self.chars[r, c]
                if ch == " ":
                    parts.append(" ")
                    continue
                rgb = tuple(int(v) for v in self.colors[r, c])
                if rgb != last:
                    parts.append(f"\x1b[38;2;{rgb[0]};{rgb[1]};{rgb[2]}m")
                    last = rgb
                parts.append(ch)
            parts.append("\x1b[0m")
            lines.append("".join(parts))
        return "\n".join(lines)


class AsciiRenderer:
    def __init__(self, cols: int = 100, ramp: str = RAMP_DETAILED,
                 invert: bool = False, gamma: float = 0.8, color_boost: float = 1.35,
                 edges: bool = True, edge_threshold: float = 0.3, fill_density: float = 0.75,
                 color_lift: float = 25.0, equalize: bool = False):
        self.cols = cols
        self.ramp = ramp
        self.invert = invert
        self.gamma = gamma
        self.color_boost = color_boost
        self.color_lift = color_lift
        # Histogram-equalise brightness; helps photos, whose tones bunch together.
        self.equalize = equalize
        self._eq_table: Optional[tuple[np.ndarray, np.ndarray]] = None
        self.edges = edges
        self.edge_threshold = edge_threshold
        # Below 1.0 the brightest areas use mid-density characters, which leaves
        # room for outlines of the eyes, brows and lips to stand out.
        self.fill_density = fill_density
        self._levels: Optional[tuple[float, float]] = None

    def grid_size(self, img: Image.Image) -> tuple[int, int]:
        w, h = img.size
        rows = max(1, int(round(self.cols * (h / w) * CHAR_ASPECT)))
        return self.cols, rows

    def render(self, img: Image.Image) -> Frame:
        cols, rows = self.grid_size(img)
        # LANCZOS keeps small features (eyes, lashes) crisp when shrinking.
        small = img.convert("RGB").resize((cols, rows), Image.LANCZOS)
        rgb = np.asarray(small, dtype=np.uint8)
        lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0
        # Stretch contrast using the subject's pixels (ignore the black background).
        # Levels are locked on the first frame so blinking doesn't flicker.
        if self._levels is None:
            fg = lum[lum > 0.03]
            lo, hi = (np.percentile(fg, 1), np.percentile(fg, 99.5)) if fg.size > 50 else (0.0, 1.0)
            self._levels = (float(lo) * 0.6, float(max(hi, lo + 0.1)))
        lo, hi = self._levels
        bg = lum <= 0.03
        if self.equalize:
            if self._eq_table is None:  # locked on first frame, like the levels
                fg = np.sort(lum[~bg]) if (~bg).sum() > 50 else np.linspace(0, 1, 256)
                self._eq_table = (fg, np.linspace(0, 1, fg.size))
            xs, ys = self._eq_table
            lum = 0.5 * np.interp(lum, xs, ys) + 0.5 * np.clip((lum - lo) / (hi - lo), 0, 1)
        else:
            lum = np.clip((lum - lo) / (hi - lo), 0, 1)
        lum = np.power(lum, self.gamma)
        lum[bg] = 0.0
        if self.invert:
            lum = 1.0 - lum
        n = len(self.ramp) - 1
        idx = np.clip((lum * self.fill_density * n).round().astype(int), 0, n)
        idx[bg] = 0
        chars = np.array(list(self.ramp))[idx]
        # Brighten colours so dark areas (hair) stay visible on a dark terminal.
        colors = np.clip(rgb.astype(np.float32) * self.color_boost + self.color_lift, 0, 255).astype(np.uint8)
        if self.edges:
            self._overlay_edges(img, cols, rows, chars, colors)
        return Frame(chars, colors)

    def _overlay_edges(self, img: Image.Image, cols: int, rows: int,
                       chars: np.ndarray, colors: np.ndarray, k: int = 6) -> None:
        """Draw strong outlines with / \\ | - _ so facial features read clearly."""
        big = img.convert("RGB").resize((cols * k, rows * k * 2), Image.LANCZOS)
        # A light blur ignores fine texture (single hair strands, skin pores).
        big = big.filter(ImageFilter.GaussianBlur(k * 0.25))
        rgb = np.asarray(big, dtype=np.float32) / 255.0
        g = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        gx = np.zeros_like(g); gy = np.zeros_like(g)
        gx[:, 1:-1] = (g[:, 2:] - g[:, :-2]) / 2
        gy[1:-1, :] = (g[2:, :] - g[:-2, :]) / 2
        kh, kw = k * 2, k

        def cells(a):
            return a.reshape(rows, kh, cols, kw).swapaxes(1, 2).reshape(rows, cols, kh * kw)

        sxx = cells(gx * gx).sum(-1); syy = cells(gy * gy).sum(-1); sxy = cells(gx * gy).sum(-1)
        mag = np.sqrt(cells(gx * gx + gy * gy)).max(-1) * k  # local contrast per cell
        # Gradient direction from the structure tensor; the edge runs across it.
        theta = 0.5 * np.arctan2(2 * sxy, sxx - syy)
        edge_ang = np.degrees(theta + np.pi / 2) % 180  # 0 = horizontal line
        # Where in the cell the edge sits vertically (for '_' vs '-').
        gyc = cells(np.abs(gy))
        row_w = gyc.reshape(rows, cols, kh, kw).sum(-1)
        ys = (row_w * np.arange(kh)).sum(-1) / np.maximum(row_w.sum(-1), 1e-6) / kh

        gcells = cells(g)
        dark_i = gcells.argmin(-1)
        rgbc = rgb.reshape(rows, kh, cols, kw, 3).swapaxes(1, 2).reshape(rows, cols, kh * kw, 3)

        mask = mag > self.edge_threshold
        for r, c in zip(*np.nonzero(mask)):
            a = edge_ang[r, c]
            if a < 22.5 or a >= 157.5:
                ch = "_" if ys[r, c] > 0.6 else "-"
            elif a < 67.5:
                ch = "\\"   # image y grows downward, so this angle slopes down-right
            elif a < 112.5:
                ch = "|"
            else:
                ch = "/"
            chars[r, c] = ch
            col = rgbc[r, c, dark_i[r, c]] * 255.0
            lumc = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
            if lumc < 120:  # lift very dark outline colours so they show on black
                col = col * (120 / max(lumc, 1.0)) if lumc > 8 else np.array([150, 120, 110])
            colors[r, c] = np.clip(col, 0, 255).astype(np.uint8)


def fit_columns(requested: Optional[int], img_aspect: float) -> int:
    """Choose a width that fits the current terminal window."""
    size = shutil.get_terminal_size((120, 40))
    max_cols = size.columns - 1
    max_rows = size.lines - 2
    by_height = int(max_rows / (img_aspect * CHAR_ASPECT))
    best = max(20, min(max_cols, by_height))
    return min(requested, max_cols) if requested else best


# ---------------------------------------------------------------- flood-in

FLOOD_STYLES = ("rain", "rise", "scatter")


def flood_frames(final: Frame, style: str = "rain", steps: int = 70,
                 scramble: float = 0.12, seed: int = 7) -> List[Frame]:
    """Frames where characters pour in and settle into `final`.

    Each cell gets an arrival time. Before it the cell is empty, for a short
    while after it shows random flickering characters, then it locks into its
    real character and colour.
      rain    - pours down from the top, each column at its own speed
      rise    - floods up from the bottom like water, with a wavy surface
      scatter - characters appear everywhere at random
    """
    rng = np.random.default_rng(seed)
    rows, cols = final.chars.shape
    r = np.arange(rows)[:, None] / max(1, rows - 1)
    c = np.arange(cols)[None, :] / max(1, cols - 1)
    if style == "rain":
        col_delay = rng.uniform(0, 0.35, size=(1, cols))
        arrival = r * 0.6 + col_delay + rng.uniform(0, 0.05, size=(rows, cols))
    elif style == "rise":
        wave = 0.06 * np.sin(c * 9 + 1.3) + 0.04 * np.sin(c * 23)
        arrival = (1 - r) * 0.8 + wave + rng.uniform(0, 0.06, size=(rows, cols))
    elif style == "scatter":
        arrival = rng.uniform(0, 0.9, size=(rows, cols))
    else:
        raise ValueError(f"unknown flood style {style!r}; choose from {FLOOD_STYLES}")
    arrival = (arrival - arrival.min()) / (arrival.max() - arrival.min()) * (1 - scramble)

    noise_chars = np.array(list("01$#@%&*+=?!/<>{}[]abcdefxyzXYZ"))
    blank = final.chars == " "
    frames = []
    for t in np.linspace(0, 1, steps):
        chars = np.full((rows, cols), " ", dtype=final.chars.dtype)
        colors = final.colors.copy()
        settled = t >= arrival + scramble
        falling = (t >= arrival) & ~settled & ~blank
        chars[settled] = final.chars[settled]
        chars[falling] = rng.choice(noise_chars, size=int(falling.sum()))
        # Flickering characters glow brighter than their final colour.
        colors[falling] = np.clip(colors[falling].astype(np.int16) + 90, 0, 255).astype(np.uint8)
        frames.append(Frame(chars, colors))
    frames.append(final)
    return frames


# ---------------------------------------------------------------- playback

BLINK_SEQUENCE = [1.0, 0.75, 0.4, 0.1, 0.0, 0.0, 0.15, 0.45, 0.8, 1.0]


def build_blink_frames(make_image: Callable[[float], Image.Image],
                       renderer: AsciiRenderer) -> dict[float, Frame]:
    """Pre-render one frame per eye-openness level used in a blink."""
    return {o: renderer.render(make_image(o)) for o in sorted(set(BLINK_SEQUENCE))}


def _enable_windows_ansi() -> None:
    if os.name == "nt":
        os.system("")  # turns on VT escape handling in the Windows console


def play(frames: dict[float, Frame], color: bool = True,
         blink_every: Sequence[float] = (2.0, 5.0), frame_time: float = 0.035,
         duration: Optional[float] = None, intro: Optional[List[Frame]] = None,
         intro_frame_time: float = 0.04) -> None:
    """Optionally play the flood-in intro, then blink at random intervals until Ctrl+C."""
    _enable_windows_ansi()
    draw = (lambda f: f.to_ansi()) if color else (lambda f: f.to_text())
    cache = {k: draw(v) for k, v in frames.items()}
    out = sys.stdout
    out.write("\x1b[?25l\x1b[2J")  # hide cursor, clear screen
    start = time.time()
    try:
        for text in [draw(f) for f in intro or []]:  # pre-build for smooth timing
            out.write("\x1b[H" + text)
            out.flush()
            time.sleep(intro_frame_time)
        if intro:
            time.sleep(1.0)
        while duration is None or time.time() - start < duration:
            out.write("\x1b[H" + cache[1.0])
            out.flush()
            time.sleep(random.uniform(*blink_every))
            seq = BLINK_SEQUENCE * (2 if random.random() < 0.15 else 1)  # sometimes a double blink
            for openness in seq:
                out.write("\x1b[H" + cache[openness])
                out.flush()
                time.sleep(frame_time)
    except KeyboardInterrupt:
        pass
    finally:
        out.write("\x1b[0m\x1b[?25h\n")
        out.flush()


# ---------------------------------------------------------------- export

def _load_mono_font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSansMono.ttf", "Menlo.ttc", "Consolas.ttf", "consola.ttf",
                 "LiberationMono-Regular.ttf", "Courier New.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def frame_to_image(frame: Frame, color: bool = True, font_size: int = 12,
                   background=(12, 12, 16)) -> Image.Image:
    font = _load_mono_font(font_size)
    bbox = font.getbbox("M")
    cw = max(1, int(round(font.getlength("M"))))
    ch = int(round(cw / CHAR_ASPECT * 0.9))  # match a terminal cell's shape
    rows, cols = frame.chars.shape
    img = Image.new("RGB", (cols * cw, rows * ch), background)
    d = ImageDraw.Draw(img)
    for r in range(rows):
        for c in range(cols):
            s = frame.chars[r, c]
            if s != " ":  # noqa
                fill = tuple(int(v) for v in frame.colors[r, c]) if color else (230, 230, 230)
                d.text((c * cw, r * ch), s, font=font, fill=fill)
    return img


def export_gif(frames: dict[float, Frame], path: str, color: bool = True,
               font_size: int = 12, intro: Optional[List[Frame]] = None) -> None:
    imgs = {k: frame_to_image(v, color, font_size) for k, v in frames.items()}
    seq: List[Image.Image] = [frame_to_image(f, color, font_size) for f in (intro or [])[::2]]
    durations: List[int] = [80] * len(seq)
    for _ in range(2):
        seq.append(imgs[1.0]); durations.append(2200)
        for o in BLINK_SEQUENCE[1:]:
            seq.append(imgs[o]); durations.append(40)
    seq[0].save(path, save_all=True, append_images=seq[1:], duration=durations, loop=0)
