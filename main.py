#!/usr/bin/env python3
"""Realistic ASCII portrait that floods in character by character, then blinks.

Examples
  python main.py                          # default portrait, rain flood-in, blinking
  python main.py --image photo.jpg        # use your own photo
  python main.py --flood rise             # flood up from the bottom (rain | rise | scatter | none)
  python main.py --gif portrait.gif       # save flood-in + blink as a GIF
  python main.py --cartoon                # the drawn cartoon face instead of a photo
"""
from __future__ import annotations

import argparse
import os
import sys

from ascii_face import renderer as R

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PORTRAIT = os.path.join(HERE, "assets", "default_portrait.jpg")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Render a face as ASCII art that floods in and blinks.")
    p.add_argument("--image", default=None, help="portrait photo to use (default: assets/default_portrait.jpg)")
    p.add_argument("--cartoon", action="store_true", help="use the drawn cartoon girl instead of a photo")
    p.add_argument("--eyes", help="manual eye boxes in the photo, 'x,y,w,h;x,y,w,h' (left;right)")
    p.add_argument("--no-crop", action="store_true", help="keep the whole photo instead of cropping to the face")
    p.add_argument("--keep-background", action="store_true", help="don't fade out the background")
    p.add_argument("--debug-detect", metavar="PNG", help="save the photo with the face/eye boxes drawn")
    p.add_argument("--width", type=int, help="width in characters (default: fit the terminal)")
    p.add_argument("--flood", choices=R.FLOOD_STYLES + ("none",), default="rain",
                   help="how the characters pour in to form the image (default: rain)")
    p.add_argument("--flood-seconds", type=float, default=3.5, help="length of the flood-in (s)")
    p.add_argument("--mono", action="store_true", help="no colours, plain characters only")
    p.add_argument("--invert", action="store_true", help="for light-background terminals (use with --mono)")
    p.add_argument("--simple", action="store_true", help="use a short 10-character ramp")
    p.add_argument("--edges", action="store_true", help="add / \\ | - outline characters (photo mode)")
    p.add_argument("--edge-threshold", type=float, default=None, help="outline sensitivity (lower = more lines)")
    p.add_argument("--blink-min", type=float, default=2.0, help="shortest pause between blinks (s)")
    p.add_argument("--blink-max", type=float, default=5.0, help="longest pause between blinks (s)")
    p.add_argument("--once", action="store_true", help="print a single frame and exit")
    p.add_argument("--gif", metavar="FILE", help="save the animation as an animated GIF")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)

    if a.cartoon:
        from ascii_face.girl import girl_face
        base, make = girl_face(1.0), girl_face
        style = dict(edges=True, edge_threshold=0.3)
    else:
        from ascii_face import photo
        path = a.image or DEFAULT_PORTRAIT
        try:
            eyes = photo.parse_eye_boxes(a.eyes) if a.eyes else None
            portrait = photo.load_portrait(path, eyes=eyes, crop=not a.no_crop,
                                           keep_background=a.keep_background)
        except (OSError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        if a.debug_detect:
            photo.debug_image(portrait).save(a.debug_detect)
            print(f"saved detection preview to {a.debug_detect}")
        if photo.cv2 is None:
            print("note: OpenCV not installed, eye positions are estimated. "
                  "pip install 'opencv-python<5' for automatic detection.", file=sys.stderr)
        elif not portrait.detected and not a.eyes:
            print("note: eyes not detected, using estimated positions. "
                  "Use --debug-detect and --eyes to adjust.", file=sys.stderr)
        base = portrait.image
        make = lambda o: photo.apply_blink(base, portrait.eyes, o)
        # Dense, photo-like shading: every tone gets a character, no outlines.
        style = dict(edges=a.edges, edge_threshold=0.6, color_boost=1.3, color_lift=30.0,
                     equalize=True, fill_density=1.0)
    if a.edge_threshold is not None:
        style["edge_threshold"] = a.edge_threshold

    cols = R.fit_columns(a.width, base.height / base.width)
    rend = R.AsciiRenderer(cols=cols, ramp=R.RAMP_SIMPLE if a.simple else R.RAMP_DETAILED,
                           invert=a.invert, **style)
    frames = R.build_blink_frames(make, rend)
    intro = None
    if a.flood != "none" and not a.once:
        steps = max(10, int(a.flood_seconds / 0.04))
        intro = R.flood_frames(frames[1.0], style=a.flood, steps=steps)

    if a.gif:
        R.export_gif(frames, a.gif, color=not a.mono, intro=intro)
        print(f"saved {a.gif}")
        return 0
    if a.once:
        R._enable_windows_ansi()
        f = frames[1.0]
        print(f.to_text() if a.mono else f.to_ansi())
        return 0

    R.play(frames, color=not a.mono, blink_every=(a.blink_min, a.blink_max), intro=intro)
    return 0


if __name__ == "__main__":
    sys.exit(main())
