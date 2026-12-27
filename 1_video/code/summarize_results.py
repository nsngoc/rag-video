"""
Collect the timing and size numbers of every processed video into one table.

Run it from the project folder (venv does not need to be active, no extra packages):

    python 1_video/code/summarize_results.py
    python 1_video/code/summarize_results.py --include-output      # also count the video that is still in output/

It reads results/<video>/timings.json, meta/chunks files in the same folder and writes

    results/summary.csv   open in Excel (UTF-8 with BOM, so Chinese names display correctly)
    results/summary.md    a Markdown table you can paste into a report

Folders without a timings.json (for example results/logs) are skipped.
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

COLUMNS = [
    ("video", "video"),
    ("language", "language"),
    ("duration_min", "duration (min)"),
    ("total_s", "total (s)"),
    ("total_per_video_min", "total / video length"),
    ("extract_s", "extract (s)"),
    ("whisper_s", "whisper (s)"),
    ("ocr_s", "OCR (s)"),
    ("ocr_calls", "OCR calls"),
    ("screenshots", "screenshots"),
    ("text_blocks", "slide text blocks"),
    ("build_chunks_s", "build_chunks (s)"),
    ("build_db_s", "build_db (s)"),
    ("chunks", "chunks"),
    ("whisper_model", "whisper model"),
    ("sentences", "ASR sentences"),
    ("peak_ram_mb", "peak RAM (MB)"),
    ("peak_vram_mb", "peak VRAM (MB)"),
    ("ok", "ok"),
]


def load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def count_lines(path):
    try:
        with open(path, encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except Exception:
        return None


def summarize(folder):
    """Return one row (dict) for a result folder, or None if it has no timings.json."""
    timings_path = folder / "timings.json"
    if not timings_path.exists():
        return None
    t = load_json(timings_path)
    video = t.get("video", {})
    steps = t.get("steps", {})
    name_file = folder / "video_name.txt"
    name = name_file.read_text(encoding="utf-8").strip() if name_file.exists() else folder.name

    def step(key, field="seconds"):
        return steps.get(key, {}).get(field)

    secs = [step(k) for k in ("extract", "build_chunks", "build_db")]
    total = round(sum(secs), 1) if all(s is not None for s in secs) else None
    duration = video.get("duration_sec")
    ram = [step(k, "peak_ram_mb") for k in steps]
    vram = [step(k, "peak_vram_mb") for k in steps]
    ram = [x for x in ram if x is not None]
    vram = [x for x in vram if x is not None]
    return {
        "video": name,
        "language": video.get("language") or load_json(folder / "meta.json").get("language"),
        "duration_min": round(duration / 60, 1) if duration else None,
        "total_s": total,
        "total_per_video_min": round(total / duration, 3) if (total and duration) else None,
        "extract_s": step("extract"),
        "whisper_s": t.get("whisper", {}).get("seconds"),
        "ocr_s": t.get("ocr", {}).get("seconds"),
        "ocr_calls": t.get("ocr", {}).get("ocr_calls"),
        "screenshots": t.get("screenshots", {}).get("count"),
        "text_blocks": t.get("ocr", {}).get("text_blocks"),
        "build_chunks_s": step("build_chunks"),
        "build_db_s": step("build_db"),
        "chunks": count_lines(folder / "chunks.jsonl"),
        "whisper_model": t.get("whisper", {}).get("model"),
        "sentences": t.get("whisper", {}).get("sentences"),
        "peak_ram_mb": max(ram) if ram else None,
        "peak_vram_mb": max(vram) if vram else None,
        "ok": t.get("ok"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--results", default=str(ROOT / "results"), help="results folder (default: results/)")
    parser.add_argument("--include-output", action="store_true", help="also read output/ (the video not yet archived)")
    args = parser.parse_args()

    results = Path(args.results)
    folders = sorted(p for p in results.iterdir() if p.is_dir()) if results.exists() else []
    if args.include_output and (ROOT / "output").exists():
        folders.append(ROOT / "output")
    rows = [r for r in (summarize(f) for f in folders) if r]
    if not rows:
        print("No timings.json found. Process a video first (python pipeline.py ...).")
        return
    rows.sort(key=lambda r: r["duration_min"] or 0)

    results.mkdir(exist_ok=True)
    keys = [k for k, _ in COLUMNS]
    headers = [h for _, h in COLUMNS]

    with open(results / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for r in rows:
            writer.writerow(["" if r[k] is None else r[k] for k in keys])

    with open(results / "summary.md", "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("|" + "|".join("---" for _ in headers) + "|\n")
        for r in rows:
            f.write("| " + " | ".join("" if r[k] is None else str(r[k]) for k in keys) + " |\n")

    print(f"{len(rows)} videos")
    print(f"{'video':24} {'lang':4} {'min':>6} {'total s':>8} {'chunks':>6} {'VRAM MB':>8}")
    for r in rows:
        print(f"{r['video'][:24]:24} {str(r['language'] or ''):4} {r['duration_min'] or 0:6.1f} "
              f"{r['total_s'] or 0:8.1f} {r['chunks'] or 0:6d} {r['peak_vram_mb'] or 0:8d}")
    print(f"\nSaved: {results / 'summary.csv'}")
    print(f"Saved: {results / 'summary.md'}")


if __name__ == "__main__":
    main()
