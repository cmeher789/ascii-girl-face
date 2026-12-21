# Realistic ASCII Portrait: Flood-in + Blinking Eyes

A Python terminal program that turns a real portrait photo into dense,
photo-like ASCII art. Characters **pour in and settle** to form the face,
then she **blinks** every few seconds.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`opencv-python` (below version 5) finds the face and eyes and cuts the person
out of the background. Without it the program still runs, with estimated
eye positions and a soft oval fade instead of a cut-out.

## Run

```bash
python main.py                      # default portrait: rain flood-in, then blinking
python main.py --flood rise         # flood up from the bottom like water
python main.py --flood scatter      # characters appear everywhere at random
python main.py --flood none         # skip the intro
python main.py --width 160          # more detail (default fits your terminal window)
python main.py --gif portrait.gif   # save flood-in + blinks as a GIF
python main.py --mono               # plain characters, no colour
python main.py --cartoon            # the original drawn cartoon girl
```

Press **Ctrl+C** to quit. Best in a true-colour terminal (Windows Terminal,
iTerm2, VS Code, most Linux terminals) with a dark background. Shrink the font
or maximise the window for a sharper face: realism grows with width.

## Use your own photo

```bash
python main.py --image path/to/face.jpg
```

1. The face is found and cropped to a head-and-shoulders portrait.
2. The person is cut out of the background (GrabCut), so the portrait floats on black.
3. Both eyes are found; each blink paints an eyelid over them using skin
   colour sampled from just above the eye, plus a lash line.

If the blink lands in the wrong place:

```bash
python main.py --image face.jpg --debug-detect check.png               # shows the boxes it found
python main.py --image face.jpg --eyes "120,134,52,52;189,140,43,43"   # x,y,w,h for left;right eye, in original photo pixels
```

A front-facing, well-lit photo with both eyes open works best.
`--keep-background` keeps the photo's background. `--edges` adds `/ \ | -`
outline characters.

## How it works

| File | What it does |
|------|--------------|
| `ascii_face/renderer.py` | Picture to ASCII: brightness (histogram-equalised) picks a character from a 70-step density ramp and each character takes the pixel's colour. Also the flood-in animation (each cell gets an arrival time, flickers with random characters, then locks in), terminal playback with ANSI codes, and GIF export. |
| `ascii_face/photo.py` | Face/eye detection (OpenCV Haar cascades), cropping, background removal, and eyelid painting for each blink frame. |
| `ascii_face/girl.py` | The drawn cartoon girl (`--cartoon`). |
| `assets/default_portrait.jpg` | Default photo, a crop of NASA's public-domain portrait of astronaut Eileen Collins (bundled with scikit-image as `astronaut`). Replace it with your own photo via `--image`. |
| `main.py` | Command-line options. |
