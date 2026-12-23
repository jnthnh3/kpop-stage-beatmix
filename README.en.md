# K-pop Stage Beatmix

[简体中文](README.md) · [Skill](SKILL.md) · [Example edit](examples/edit.json) · [MIT](LICENSE)

A practical stage-mix guide and a local command-line editor. Match movement across performances, keep the original dance speed and time a change of costume to a beat. The editor works without an AI service. The detailed editing notes are in Chinese.

![Three stages from the offline prism demo](assets/preview.jpg)

## First run

Open the extracted folder containing `beatmix.py`. Use 64-bit Python 3.12 (the dependency pins target 3.10–3.13). Install [FFmpeg with FFprobe](https://ffmpeg.org/download.html), preferably version 6 or newer, with libx264 and AAC support. Make both tools available on PATH or set `FFMPEG` and `FFPROBE` to their executable paths.

On macOS or Linux, use a new virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python beatmix.py doctor
python beatmix.py demo --out demo-output
```

On Windows PowerShell, use the environment's interpreter directly.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe beatmix.py doctor
.\.venv\Scripts\python.exe beatmix.py demo --out demo-output
```

Open `demo-output/master.mp4`. The six-second example generates local test videos, mask tracks and a stereo score. No footage, API keys or model weights are needed. For a second take, change `"shape": "sweep"` to `"shape": "round"` in the second clip of `demo-output/edit.json`. Check the plan, then render into a new folder.

**macOS / Linux** (with the venv activated)

```bash
python beatmix.py check demo-output/edit.json
python beatmix.py render demo-output/edit.json --out second-take
```

**Windows PowerShell** (no activation required)

```powershell
.\.venv\Scripts\python.exe beatmix.py check demo-output/edit.json
.\.venv\Scripts\python.exe beatmix.py render demo-output/edit.json --out second-take
```

Compare `second-take/master.mp4` with the original, and check `second-take/report.json`. Always use a new output folder. On Windows, keep using `.\.venv\Scripts\python.exe` in place of `python` in all commands below.

## Cut your own clips

Use local, square-pixel, constant-frame-rate SDR material. Combine clips within one family, such as 30 and 60 fps, 25 and 50, or 29.97 and 59.94. Use at least three seconds per video and six seconds of music for this example.

```bash
python beatmix.py beats media/song.mp3
python beatmix.py init media/a.mp4 media/b.mp4 --music media/song.mp3 --bpm 120 --beats 4 --size 1080x1920 --out edit.json
python beatmix.py check edit.json
python beatmix.py render edit.json --out export
```

- `beats` estimates a steady pulse and phase. Listen first, then supply your own BPM. Specify `--first-beat` in seconds after `--music-start`. Optional `--in-points 0.2 0.4` gives one start time in seconds per source. The editor does not identify performers, license footage or choose matching choreography.
- The project stores paths relative to the JSON. `at` is the destination frame and `first` is the native source frame. To change a shot without retiming, move `first` and check both cuts. `focus` is a normalized source centre. `safe` is an optional clean rectangle, `[left, top, right, bottom]`. `zoom` starts at 1.0.
- The default `light` mode accents the cut. `cut` uses direct cuts. For a subject reveal, add `--masks media/a-mask.mp4 media/b-mask.mp4` to `init` in the same order as the clips. This selects `body`. White denotes the performer, black denotes the background. Match fps, length and dimensions exactly. Alternatively, use `init --mode body`, install `requirements-rvm.txt` and pass `--rvm path/to/model.onnx` to `check` and `render` with a compatible [FP32 RVM model](https://github.com/PeterL1n/RobustVideoMatting/releases/tag/v1.0.0). The model is optional and never downloaded by the CLI.
- The music replaces the original camera audio. `--punch` reinforces selected hits. Keep a real gesture or expression after the last beat. Check the video as well as `report.json` and `trace.csv`. Code 2 with a completed render indicates findings to review, including intentional fades. The phone archive contains the verified sharing MP4.
- Run `python scripts/selftest.py --media .` for the small integration test. To install as a [Codex skill](https://developers.openai.com/codex/skills/), place this folder at `.agents/skills/kpop-stage-beatmix/` in your project and install the dependencies. Invoke `$kpop-stage-beatmix` with your local files and edit brief.

[MIT](LICENSE) covers the project's code and documentation. Obtain permission for any source footage, music or separately supplied models you use.
