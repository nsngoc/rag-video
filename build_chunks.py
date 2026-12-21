import re
import sys
import json
from pathlib import Path

# ------------------------------------------------------------------
# Settings you can edit
# ------------------------------------------------------------------
DEFAULT_SETTINGS = {
    "target_sec": 45, "max_words": 180, "overlap": 1,
    "min_words": 2, "min_overlap_sec": 3,
    "slide_boundary_window_sec": 15,
    "min_chunk_sec": 20
}
settings_path = Path("settings.json")
if settings_path.exists():
    with open(settings_path, encoding="utf-8") as f:
        SETTINGS = {**DEFAULT_SETTINGS, **json.load(f)}
else:
    SETTINGS = DEFAULT_SETTINGS
TARGET_SEC = SETTINGS["target_sec"]
MAX_WORDS = SETTINGS["max_words"]
OVERLAP = SETTINGS["overlap"]
MIN_WORDS = SETTINGS["min_words"]
MIN_OVERLAP_SEC = SETTINGS["min_overlap_sec"]
# 換頁切點至少要離片段開頭這麼多秒才採用；鏡頭一直切換（畫面文字一直變）時，
# 才不會把影片切成好幾百個只有幾秒的碎片段
MIN_CHUNK_SEC = SETTINGS["min_chunk_sec"]
# ------------------------------------------------------------------

VIDEO_NAME = sys.argv[1] if len(sys.argv) > 1 else "video"
OUT = Path("output")
FRAMES = OUT / "frames"


def load_interval():
    """Seconds between screenshots, saved by extract.py."""
    meta = OUT / "meta.json"
    if meta.exists():
        with open(meta, encoding="utf-8") as f:
            return json.load(f)["interval"]
    print("Warning: output/meta.json not found, assuming one screenshot every 5 seconds.")
    return 5


INTERVAL = load_interval()


def load_json(path):
    if not path.exists():
        sys.exit(f"File not found: {path}. Run extract.py first.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------
# 1. Clean
# ------------------------------------------------------------------
def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()


WORD_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")


def count_words(text):
    """英文以單字計算；中文沒有空格，每個中文字算一個字。"""
    return len(WORD_RE.findall(text))


whisper = load_json(OUT / "whisper.json")
ocr = load_json(OUT / "ocr.json")

segments = []
for s in whisper:
    text = clean_text(s["text"])
    if count_words(text) >= MIN_WORDS:
        segments.append({"start": s["start"], "end": s["end"], "text": text})

ocr_blocks = []
for b in ocr:
    text = clean_text(b["text"])
    if len(text) >= 4:
        ocr_blocks.append({"start": b["start"], "end": b["end"], "text": text})

print(f"Speech sentences kept: {len(segments)} / {len(whisper)}")
print(f"Slide text blocks kept: {len(ocr_blocks)} / {len(ocr)}")
if not segments:
    sys.exit("No speech text found in whisper.json.")


# ------------------------------------------------------------------
# 2. Chunking: group sentences, never cut inside a sentence
# ------------------------------------------------------------------
def make_chunks(segs, slide_blocks):
    groups = []
    # OCR 區塊只會在換頁或內容明顯改變時新增，因此其起始時間是優先切塊點。
    slide_boundaries = [b["start"] for b in slide_blocks[1:]]
    used_boundaries = set()
    i = 0
    while i < len(segs):
        j = i
        split_at_slide = False
        words = 0
        while j < len(segs):
            words += count_words(segs[j]["text"])
            j += 1
            duration = segs[j - 1]["end"] - segs[i]["start"]
            if duration >= TARGET_SEC or words >= MAX_WORDS:
                break
        # 若這段語音涵蓋投影片/標題轉換，優先在轉換最近的句界切開；
        # 只有沒有轉換點時，才沿用固定秒數與字數上限。
        if j > i:
            chunk_start = segs[i]["start"]
            chunk_end = segs[j - 1]["end"]
            transitions = [t for t in slide_boundaries
                           if t not in used_boundaries
                           and chunk_start + MIN_CHUNK_SEC <= t <= chunk_end]
            if transitions:
                split_at_slide = True
                boundary = transitions[0]
                candidates = list(range(i + 1, j + 1))
                window = SETTINGS["slide_boundary_window_sec"]
                nearby = [k for k in candidates
                          if abs(segs[k - 1]["end"] - boundary) <= window]
                # 先在設定的搜尋範圍內找句界，沒有時仍選最近句界確保換頁能切開。
                j = min(nearby or candidates,
                        key=lambda k: abs(segs[k - 1]["end"] - boundary))
                used_boundaries.add(boundary)
        groups.append(segs[i:j])
        if j >= len(segs):
            break
        # 換頁邊界不做句子重疊，避免下一塊又帶入上一頁的內容。
        i = j if split_at_slide else max(j - OVERLAP, i + 1)
    return groups


# ------------------------------------------------------------------
# 3. Alignment: attach slide text by time overlap
# ------------------------------------------------------------------
def time_overlap(a_start, a_end, b_start, b_end):
    return min(a_end, b_end) - max(a_start, b_start)


def frame_path(t):
    """Screenshot closest to second t (or None if there are no screenshots)."""
    files = sorted(FRAMES.glob("frame_*.jpg"))
    if not files:
        return None
    index = min(max(round(t / INTERVAL), 0), len(files) - 1)
    return files[index].as_posix()


chunks = []
for n, group in enumerate(make_chunks(segments, ocr_blocks), start=1):
    start = group[0]["start"]
    end = group[-1]["end"]
    speech_text = " ".join(s["text"] for s in group)

    matches = []
    for b in ocr_blocks:
        ov = time_overlap(start, end, b["start"], b["end"])
        if ov >= MIN_OVERLAP_SEC:
            matches.append((ov, b))
    matches.sort(key=lambda m: m[1]["start"])  # in the order they appear

    slide_text = " ; ".join(dict.fromkeys(b["text"] for _, b in matches))

    if matches:
        # main slide = the one on screen the longest; use a screenshot from its middle
        _, main = max(matches, key=lambda m: m[0])
        t = (max(start, main["start"]) + min(end, main["end"])) / 2
    else:
        t = (start + end) / 2  # picture-only part: use the middle of the chunk

    if slide_text:
        combined = f"Slide: {slide_text}. Speech: {speech_text}"
    else:
        combined = f"Speech: {speech_text}"

    chunks.append({
        "id": f"{VIDEO_NAME}_{n:03d}",
        "video": VIDEO_NAME,
        "start": round(start, 1),
        "end": round(end, 1),
        "speech_text": speech_text,
        "slide_text": slide_text,
        "image": frame_path(t),
        "combined_text": combined,
    })

# ------------------------------------------------------------------
# 4. Save as JSONL (one chunk per line)
# ------------------------------------------------------------------
out_path = OUT / "chunks.jsonl"
with open(out_path, "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")

# A caption backup made by add_captions.py belongs to the OLD chunks: remove it,
# otherwise add_captions.py would restore the old chunks.
old_backup = OUT / "chunks_before_captions.jsonl"
if old_backup.exists():
    old_backup.unlink()
    print("Removed the old caption backup. Run add_captions.py again if you use BLIP.")

print(f"\nCreated {len(chunks)} chunks -> {out_path}\n")
for c in chunks:
    words = count_words(c["speech_text"])
    print(f"{c['id']}  {c['start']:6.1f}s -> {c['end']:6.1f}s  {words:3d} words  "
          f"image={Path(c['image']).name if c['image'] else None}")
    print(f"    slide : {c['slide_text'][:80] or '(no slide text)'}")
    print(f"    speech: {c['speech_text'][:80]}...")
