import re
import sys
import time
import argparse
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent
RUNS = BASE / "runs"
STEPS = ["extract", "build_chunks", "add_captions", "build_db"]

parser = argparse.ArgumentParser()
parser.add_argument("target", nargs="?", help="video file, or the name of an already processed video")
parser.add_argument("--captions", action="store_true", help="also run add_captions.py (BLIP)")
parser.add_argument("--from", dest="from_step", choices=STEPS, help="start from this step")
parser.add_argument("--skip-whisper", action="store_true", help="extract: keep the old whisper.json")
parser.add_argument("--search", action="store_true", help="open search.py for this video")
parser.add_argument("--answer", action="store_true", help="open answer.py for this video")
parser.add_argument("--list", action="store_true", help="list processed videos")
args = parser.parse_args()


def mark(path):
    return "yes" if path.exists() else "-"


if args.list:
    if not RUNS.exists() or not any(RUNS.iterdir()):
        sys.exit("No video processed yet.")
    print(f"{'name':24} whisper  ocr  chunks  database")
    for d in sorted(RUNS.iterdir()):
        if d.is_dir():
            o = d / "output"
            print(f"{d.name:24} {mark(o / 'whisper.json'):7}  {mark(o / 'ocr.json'):3}  "
                  f"{mark(o / 'chunks.jsonl'):6}  {mark(o / 'chroma_db')}")
    sys.exit(0)

if not args.target:
    parser.error("give a video file or the name of a processed video (or use --list)")

# ---- work out the name, the run folder and the video file ----
candidate = Path(args.target)
if candidate.is_file():
    video = candidate.resolve()
    name = re.sub(r"[^\w\-]+", "_", video.stem).strip("_") or "video"
    run_dir = RUNS / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "video_path.txt").write_text(str(video), encoding="utf-8")
else:
    name = args.target
    run_dir = RUNS / name
    if not run_dir.is_dir():
        sys.exit(f"'{args.target}' is neither a video file nor a processed video. "
                 "Use --list to see the processed videos.")
    path_file = run_dir / "video_path.txt"
    video = Path(path_file.read_text(encoding="utf-8").strip()) if path_file.exists() else None


def run_script(script, extra=()):
    """Run one of our scripts with the run folder as the working folder."""
    cmd = [sys.executable, str(BASE / script), *extra]
    return subprocess.run(cmd, cwd=run_dir).returncode


# ---- interactive tools ----
if args.search or args.answer:
    script = "search.py" if args.search else "answer.py"
    if not (run_dir / "output" / "chroma_db").exists():
        sys.exit(f"No database for '{name}' yet. Run: python pipeline.py {name} --from build_db")
    sys.exit(run_script(script))

# ---- pipeline steps ----
steps = [s for s in STEPS if s != "add_captions" or args.captions]
if args.from_step:
    steps = steps[steps.index(args.from_step):] if args.from_step in steps else STEPS[STEPS.index(args.from_step):]

print(f"Video : {name}\nFolder: {run_dir}\nSteps : {', '.join(steps)}\n")
for step in steps:
    extra = []
    if step == "extract":
        if video is None or not video.is_file():
            sys.exit("The video file is unknown or missing. Give the video path again.")
        extra = [str(video)] + (["--skip-whisper"] if args.skip_whisper else [])
    elif step == "build_chunks":
        extra = [name]

    print(f"===== {step} =====", flush=True)
    start = time.time()
    code = run_script(f"{step}.py", extra)
    print(f"===== {step}: {'done' if code == 0 else 'FAILED'} ({time.time() - start:.0f} s) =====\n", flush=True)
    if code != 0:
        sys.exit(f"Stopped at step '{step}'. Fix the problem, then run:\n"
                 f"  python pipeline.py {name} --from {step}")

print(f"All done. Next:\n  python pipeline.py {name} --search\n  python pipeline.py {name} --answer")
