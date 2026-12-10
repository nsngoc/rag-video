import os
import sys
import json
import shutil
import argparse
import subprocess
from pathlib import Path

# BASE = the folder where the code lives (venv_ocr, orc_worker.py and the default
# settings.json are there). The DATA (output/, settings.json copy) lives in the
# folder you run the script from, so every video can have its own folder.
BASE = Path(__file__).resolve().parent
SETTINGS_FILE = Path("settings.json")
OCR_PYTHON = BASE / "venv_ocr" / "Scripts" / "python.exe"  # Python of the OCR environment
OCR_WORKER = BASE / "orc_worker.py"

if not SETTINGS_FILE.exists():
    if not (BASE / "settings.json").exists():
        sys.exit(f"settings.json not found in {BASE}.")
    shutil.copy(BASE / "settings.json", SETTINGS_FILE)  # per-video copy you can edit
    print("Copied settings.json into this folder (edit it to tune this video only).")
with open(SETTINGS_FILE, encoding="utf-8") as f:
    SETTINGS = json.load(f)

INTERVAL = SETTINGS["interval"]  # seconds between screenshots
WHISPER_MODEL = SETTINGS.get("whisper_model", "small.en")

parser = argparse.ArgumentParser()
parser.add_argument("video", nargs="?", default="video.mp4")
parser.add_argument("--ocr-only", action="store_true",
                    help="reuse existing screenshots, only redo OCR")
parser.add_argument("--skip-whisper", action="store_true",
                    help="take new screenshots and run OCR, but skip audio/Whisper")
args = parser.parse_args()

OUT = Path("output")
FRAMES = OUT / "frames"
AUDIO = OUT / "audio.wav"
META = OUT / "meta.json"

take_frames = not args.ocr_only
run_whisper = not (args.ocr_only or args.skip_whisper)


def run(cmd):
    subprocess.run(cmd, check=True)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ------------------------------------------------------------------
# 1. Prepare folders
# ------------------------------------------------------------------
OUT.mkdir(exist_ok=True)

if args.ocr_only:
    if not list(FRAMES.glob("frame_*.jpg")):
        sys.exit("No screenshots found in output/frames. "
                 "Run once without --ocr-only first.")
    if not META.exists():
        sys.exit("output/meta.json not found, so the screenshot interval is unknown. "
                 "Run: python extract.py video.mp4 --skip-whisper")
    print("Using the saved screenshots (interval in output/meta.json)")
else:
    if not Path(args.video).exists():
        sys.exit(f"Video file not found: {args.video}")
    if FRAMES.exists():
        shutil.rmtree(FRAMES)  # remove old screenshots when re-running
    FRAMES.mkdir()

# ------------------------------------------------------------------
# 2. Extract screenshots and audio with FFmpeg
# ------------------------------------------------------------------
if take_frames:
    print(f"[1/4] Extracting screenshots (one every {INTERVAL} second(s))...")
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", args.video,
         "-vf", f"fps=1/{INTERVAL}", str(FRAMES / "frame_%04d.jpg")])
    save_json({"interval": INTERVAL}, META)  # orc_worker.py and build_chunks.py read this
if run_whisper:
    print("      Extracting audio...")
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", args.video,
         "-vn", "-ac", "1", "-ar", "16000", str(AUDIO)])

# ------------------------------------------------------------------
# 3. Whisper: speech -> text (GPU if available, otherwise CPU)
# ------------------------------------------------------------------
if run_whisper:
    from faster_whisper import WhisperModel

    def load_model(use_gpu):
        if use_gpu:
            import torch  # import first: it loads the CUDA libraries on Windows
            return WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
        return WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")

    def transcribe(model):
        segments, _info = model.transcribe(str(AUDIO), language="en", vad_filter=True)
        result = []
        for seg in segments:  # the work happens while we loop over the segments
            item = {"start": round(seg.start, 1), "end": round(seg.end, 1),
                    "text": seg.text.strip()}
            result.append(item)
            print(f"   {item['start']:7.1f} -> {item['end']:7.1f} | {item['text']}")
        return result

    try:
        model = load_model(SETTINGS["use_gpu"])
        print(f"[2/4] Whisper ({WHISPER_MODEL}) is listening on "
              f"{'GPU' if SETTINGS['use_gpu'] else 'CPU'}...")
        whisper_result = transcribe(model)
    except Exception as e:
        if not SETTINGS["use_gpu"]:
            raise
        print(f"   GPU failed ({e}). Falling back to CPU (slower)...")
        whisper_result = transcribe(load_model(False))

    save_json(whisper_result, OUT / "whisper.json")
    print(f"   Done: {len(whisper_result)} sentences. Saved to output/whisper.json")
else:
    print("[2/4] Skipped Whisper (keeping the existing output/whisper.json)")

# ------------------------------------------------------------------
# 4. OCR: run orc_worker.py in the OCR environment (separate process)
# ------------------------------------------------------------------
print("[3/4] OCR worker is reading text from the screenshots...")
if not OCR_PYTHON.exists():
    sys.exit(f"OCR environment not found: {OCR_PYTHON}\n"
             "Create it first (python -m venv venv_ocr, then install paddlepaddle-gpu and paddleocr).")
if not OCR_WORKER.exists():
    sys.exit(f"{OCR_WORKER} not found in the project folder.")

env = dict(os.environ, PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True")
run_result = subprocess.run([str(OCR_PYTHON), str(OCR_WORKER)], env=env)
if run_result.returncode != 0:
    sys.exit(f"OCR worker failed (exit code {run_result.returncode}). See the messages above.")
if not (OUT / "ocr.json").exists():
    sys.exit("OCR worker finished but output/ocr.json was not created.")

# ------------------------------------------------------------------
# 5. Summary
# ------------------------------------------------------------------
print("[4/4] Finished!")
print("Open these files in the output folder to see the results:")
print("  - output/whisper.json  (speech)")
print("  - output/ocr.json      (on-screen text)")
