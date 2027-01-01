# How the worm videos are made

This folder holds everything behind the videos of the simulated C. elegans worm: the drawing code, the music, the voice settings, the prompts, the words of every video, and which recording each one uses. With it, every video can be made again.

The videos show version 16 of the worm, a computer simulation with 302 nerve cells, adult wiring and learning off. Every glow in a video is a recorded value from one of its runs. Some connections between its cells were added by hand, and every description says so.

## What is here

| Folder | What it holds |
|---|---|
| code | The programs that draw, speak and mix the videos |
| code/older-versions | Earlier versions, kept as they were |
| music | The two programs that compute the music, and the four pieces |
| recordings | The runs of the worm that the videos are drawn from |
| cell-shapes | The names of the 302 cells, and how to build their shapes |
| voice-model | Where the voice files go |
| prompts | What Claude was asked for, the look, and the prompts for the intro and outro art |
| scripts | The title, voice lines, on-screen text and description of every video |

See LICENSES.md for what comes from other people, and CHANGES.md for what changed and why.

## Setting up

Made with Python 3.13, NumPy 2.5.3, skia-python 144.1, OpenCV 5.1.0.95 (headless), kokoro-onnx 0.7.0, soundfile 0.14.0 and FFmpeg 6.1.1, on Linux.

1. Install the Python packages: `pip install numpy skia-python opencv-python-headless kokoro-onnx soundfile`
2. Install FFmpeg, and the Inter typeface as OpenType files. `code/wormviz.py` looks for them in the folder where Debian and Ubuntu's `fonts-inter` package puts them.
3. Put the two voice files in `voice-model`, as its README says.
4. Build the cell shapes, as the README in `cell-shapes` says.

The programs find everything from their own place in this folder. Voice lines are kept in a `work` folder, which they make.

## Making a video

Run these from the `code` folder.

| Video | How |
|---|---|
| A Short | `python3 shorts.py nose out.mp4` |
| A Short for one day | `python3 shorts.py d7 out.mp4` (d1 to d30; d11 and d25 need two files of other people's data, see the README in `recordings`) |
| Test pictures only | `python3 shorts.py nose out stills auto` |
| The 3D hologram tour, wide | `python3 hologram.py out.mp4` |
| The 3D hologram tour, upright | `HV=1080x1920 python3 hologram.py out.mp4` |
| One part of long video 1 | `python3 long1.py nose parts/nose.mp4` |
| Long video 1 put together | `python3 assemble.py parts out.mp4` |
| Start here (the explainer) | `python3 long1.py start parts/start.mp4`, then `python3 assemble.py parts out.mp4 start` |
| What we're doing and why | `python3 long1.py why parts/why.mp4`, then `python3 assemble.py parts out.mp4 why outro` |
| Long video 2, the ten minutes | `python3 long1.py ten parts/ten.mp4` |
| One story of long video 3 | `python3 walkthrough.py nose parts/nose.mp4` (nose, turn, smell, added, end) |
| Long video 3 put together | `python3 assemble.py parts out.mp4 open title nose turn3 smell plate added end outro` |

The part `turn` of long video 1 still works, but it is no longer in the video, because turning is off the list (see `CHANGES.md`).

The names for Shorts are speed, straight, backup, turn, nose, tap, repel (harmful chemical), light, food, slow, eat, search, poop (defecation), salt, warm, co2, scent, cells and score. Each page in `scripts` gives the exact line.

`python3 write_scripts.py` writes the pages in `scripts` again from the programs, so the words there always match the videos.

A Short takes about two minutes on four processor cores. The hologram tour takes about ten.

## How a Short is put together

1. A recording is opened: the body at 25 points, all 302 cells and the muscles, 40 times a second.
2. The voice lines are spoken first, and each scene is made at least as long as its lines.
3. Every frame is drawn from the recorded values for that moment.
4. The music is laid under the voice and dips while it speaks. The loudness is set to -15 LUFS.

Made with help from Claude.
