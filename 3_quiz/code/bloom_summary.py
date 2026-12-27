"""
Print a short summary of the Bloom labels that bloom_quiz.py saved for one or more videos.
No Gemini call, no extra packages.

    python bloom_summary.py results\\mit_prob_l01 results\\mit_1806_l01

Each folder must contain bloom_levels.json (and topics.json) written by
    python bloom_quiz.py --chunks results\\<video>\\chunks.jsonl --classify-only --out results\\<video>
"""
import collections
import json
import sys
from pathlib import Path

LEVELS = ["remember", "understand", "apply", "analyze", "evaluate", "create"]


def mmss(sec):
    sec = int(sec)
    h, rest = divmod(sec, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def summarize(folder):
    folder = Path(folder)
    path = folder / "bloom_levels.json"
    if not path.exists():
        print(f"== {folder}: bloom_levels.json not found (run bloom_quiz.py --classify-only first)\n")
        return
    labels = json.loads(path.read_text(encoding="utf-8"))
    used = [v for v in labels.values() if not v.get("skip")]
    skipped = len(labels) - len(used)
    counts = collections.Counter(v["level"] for v in used)
    conf = [v.get("confidence", 0) for v in used]
    mean_conf = sum(conf) / len(conf) if conf else 0
    print(f"== {folder.name}: {len(labels)} chunks, {skipped} skipped, mean confidence {mean_conf:.2f}")
    for lv in LEVELS:
        n = counts.get(lv, 0)
        share = 100 * n / len(used) if used else 0
        print(f"   {lv:<11}{n:>4}  {share:5.1f}%  {'#' * round(share / 2)}")
    topics_path = folder / "topics.json"
    if topics_path.exists():
        topics = json.loads(topics_path.read_text(encoding="utf-8"))
        print(f"   topics: {len(topics)} ranges, {len({t['topic'] for t in topics})} different names")
        for t in topics:
            print(f"     {mmss(t['start'])}-{mmss(t['end'])}  {t['topic']}")
    print()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for folder in sys.argv[1:]:
        summarize(folder)
