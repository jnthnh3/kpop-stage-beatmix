#!/usr/bin/env python3
"""Local entry point for K-pop Stage Beatmix. No installation-time model downloads."""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from verify_mix import tool


def doctor(model=None):
    """Check actual command capabilities. Also works before NumPy and OpenCV are installed."""
    faults = []
    print(f"Python {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        faults.append("Use Python 3.10 or newer. Use 3.10–3.13 with the supplied pins.")
    for module in ("numpy", "cv2"):
        try:
            mod = importlib.import_module(module)
            print(f"{module} {mod.__version__}")
        except (ImportError, OSError) as exc:
            faults.append(f"{module}: {exc}. Run python -m pip install -r requirements.txt")
    for exe in ("ffmpeg", "ffprobe"):
        try:
            path = tool(exe)
            def query(flag):
                return subprocess.check_output([path, "-hide_banner", flag],
                    stderr=subprocess.STDOUT).decode("utf-8", "replace")
            print(query("-version").splitlines()[0])
            if exe == "ffmpeg":
                enc = query("-encoders")
                filters = query("-filters")
                for cap in ("libx264", "aac", "pcm_s16le"):
                    if not any(line.split()[1:2] == [cap] for line in enc.splitlines()):
                        faults.append("FFmpeg lacks encoder " + cap)
                for cap in ("scale", "ebur128", "blackdetect", "freezedetect"):
                    if not any(line.split()[1:2] == [cap] for line in filters.splitlines()):
                        faults.append("FFmpeg lacks filter " + cap)
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            faults.append(f"{exe}: {exc}. Use a full FFmpeg distribution.")
    if model and not faults:
        try:
            import numpy as np
            from stagefx import Matte
            r = Matte(model)
            r(np.zeros((96, 64, 3), np.uint8), 0)
            print("Optional RVM inference OK")
        except Exception as exc:
            faults.append(f"Optional RVM: {exc}")
    if faults:
        raise ValueError("\n".join(faults))
    print("Ready. Use the same Python interpreter to run beatmix.py demo --out demo-output.")


def parse():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--version",action="version",version="%(prog)s 1.0.1")
    commands = cli.add_subparsers(dest="cmd", required=True)
    d = commands.add_parser("doctor", help="check dependencies without modifying the system")
    d.add_argument("--rvm", type=Path, help="also test a local FP32 RVM ONNX model")
    beats = commands.add_parser("beats",help="suggest a tempo and beat offset for manual review")
    beats.add_argument("audio",type=Path)
    beats.add_argument("--start",type=float,default=0.)
    beats.add_argument("--seconds",type=float,default=24.)
    demo = commands.add_parser("demo", help="generate an offline example and render both videos")
    demo.add_argument("--out", type=Path, required=True, help="a new output folder")
    project = commands.add_parser("init", help="make a starter beat grid for local video and music")
    project.add_argument("videos", type=Path, nargs="+", help="local video files in playback order")
    project.add_argument("--music", type=Path, required=True, help="local audio or a video with audio")
    project.add_argument("--bpm", required=True, type=float, help="measured tempo of the chosen recording")
    project.add_argument("--beats", type=int, default=4, help="beats per shot (default 4)")
    project.add_argument("--in-points", type=float, nargs="+", help="first visible source second per clip")
    project.add_argument("--music-start", type=float, default=0., help="trim audio from this second")
    project.add_argument("--first-beat", type=float, default=0., help="seconds to the first beat after trim")
    project.add_argument("--size", default="720x1280", help="WIDTHxHEIGHT, e.g. 1080x1920")
    project.add_argument("--mode", choices=("light", "cut", "body"),
                         help="light by default, or body when --masks is supplied")
    project.add_argument("--masks", type=Path, nargs="+",
                         help="one aligned grayscale mask video per source, in the same order")
    project.add_argument("--punch", action="store_true", help="accent selected downbeats")
    project.add_argument("--out", type=Path, required=True, help="new JSON edit file")
    for name,desc in (("check", "validate the edit and media"), ("render", "produce local MP4s, ZIP and reports")):
        p=commands.add_parser(name, help=desc)
        p.add_argument("plan", type=Path)
        p.add_argument("--rvm", type=Path, help="optional FP32 ONNX model in place of masks")
        if name=="render":
            p.add_argument("--out", type=Path, required=True, help="new output folder")
            p.add_argument("--cap-mb", type=float, help="optional per-deliverable size limit")
            p.add_argument("--cache", type=Path, help="optional folder for reusable encoded segments")
    return cli.parse_args()


def run(args):
    if args.cmd == "doctor":
        doctor(args.rvm)
        return 0
    if args.cmd == "beats":
        from tempo import analyse
        print(json.dumps(analyse(args.audio,args.start,args.seconds),indent=2))
        return 0
    import footage
    if args.cmd == "init":
        footage.initialise(args)
        return 0
    if args.cmd == "check":
        _, info = footage.load(args.plan, args.rvm)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0
    dest = args.out.resolve()
    if dest.exists() or args.out.is_symlink():
        raise ValueError(f"Select a new output directory. Already exists: {args.out}")
    dest.parent.mkdir(parents=True,exist_ok=True)
    cache=getattr(args,"cache",None)
    if cache and (cache.resolve()==dest or dest in cache.resolve().parents):
        raise ValueError("Place the optional cache outside the new output directory.")
    with tempfile.TemporaryDirectory(prefix="beatmix-",dir=dest.parent) as tmp:
        job=Path(tmp)/"result"
        job.mkdir()
        if args.cmd=="demo":
            from demo_source import generate
            plan=generate(job)
            status=footage.render(plan,job)
        else:
            status=footage.render(args.plan,job,args.rvm,args.cap_mb,cache)
        if dest.exists():
            raise ValueError(f"Output appeared while rendering: {dest}")
        job.rename(dest)
    print("Saved:",dest)
    print("Open master.mp4. Read report.json before sharing.")
    return status


if __name__ == "__main__":
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        sys.exit(run(parse()))
    except (KeyboardInterrupt, BrokenPipeError):
        sys.exit("Stopped. Use a new directory when retrying.")
    except ImportError as exc:
        sys.exit(f"beatmix: {exc}. Run python beatmix.py doctor and install the requested dependencies.")
    except Exception as exc:
        # Third-party decoders raise their own exception types. Provide a single useful message.
        if os.environ.get("BEATMIX_DEBUG")=="1":
            raise
        sys.exit(f"beatmix: {exc}")
