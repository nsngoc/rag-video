"""
Bloom-level multiple-choice quiz generator (works on the chunks.jsonl made by the pipeline).

    Step 1  classify every chunk into one Bloom level (remember ... create) and one topic with Gemini
    Step 2  for the level you ask for, write multiple-choice questions from the matching chunks
            (if the video has no chunk of that level, questions are built from the closest
             chunks and marked as "extension" questions). Chunks are picked so that different
             topics are covered and the same topic is not asked again and again.

Usage (from the project folder, after pipeline.py has run):
    python 3_quiz/code/bloom_quiz.py                                  # all levels, 2 questions each
    python 3_quiz/code/bloom_quiz.py --level apply --n 3              # only the "apply" level, 3 questions
    python 3_quiz/code/bloom_quiz.py --chunks results/big_data/chunks.jsonl --lang zh
    python 3_quiz/code/bloom_quiz.py --classify-only                  # only step 1, print the level of each chunk
    python 3_quiz/code/bloom_quiz.py --model gemini-3.5-flash         # use another Gemini model
    python 3_quiz/code/bloom_quiz.py --no-verify                      # skip the answer check

Output (in the folder given by --out, default output/):
    bloom_levels.json   level, topic, reason and confidence for each chunk
    topics.json         the topics of the video with their time ranges
    quiz.json           all questions (for a website / later use)
    quiz.md             readable version with answers and source times

Gemini key: same as rag.py (gemini_key.txt or env GEMINI_API_KEY).
"""
import argparse
import collections
import json
import math
import random
import zlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "2_search_qa" / "code"))   # rag.py lives there
from rag import Gemini, load_api_key, load_settings, mmss, ROOT

LEVELS = ["remember", "understand", "apply", "analyze", "evaluate", "create"]
LEVEL_ZH = {"remember": "牢記", "understand": "理解", "apply": "應用",
            "analyze": "分析", "evaluate": "鑑定", "create": "創造"}
# Verbs per level (from the Bloom pyramid used in our report). They steer the question style.
LEVEL_VERBS = {
    "remember": "define, list, state, repeat, recall",
    "understand": "classify, describe, explain, identify, report",
    "apply": "use, carry out, solve, give an example, interpret, operate",
    "analyze": "compare, contrast, distinguish, examine, relate, differentiate",
    "evaluate": "judge, justify, defend, assess, critique, choose and support a decision",
    "create": "design, build, propose, plan, develop, formulate",
}
LEVEL_RULE = {
    "remember": "Ask for a fact, term or number that the video states directly.",
    "understand": "Ask the student to recognise the correct explanation of an idea in the video.",
    "apply": "Describe a NEW short situation and ask which idea or method from the video fits it.",
    "analyze": "Ask about differences, similarities or relations between two ideas from the video.",
    "evaluate": "Give several statements or options and ask which is correct or best, with a reason.",
    "create": "Ask which proposed design/plan best fits a goal, using ideas from the video.",
}

CLASSIFY_SYSTEM = """You label parts of a lecture video with Bloom's revised taxonomy.
For each part decide the HIGHEST cognitive level the part asks of or teaches the viewer:
remember (recall facts/terms), understand (explain/classify ideas), apply (use in a new situation, examples),
analyze (compare/relate ideas), evaluate (judge/justify, quiz questions), create (design something new).
Most lecture parts are remember or understand; do not inflate the level.
"Speech" is automatic speech recognition and "Slide" is OCR: both can contain errors.
If the speech looks like repeated garbage, rely on the slide text and say so in the reason.
Also give each part a TOPIC: a short noun phrase (2 to 5 words) naming what the part is about, in English.
Use the same exact topic text for neighbouring parts about the same subject. Use about one topic per
1 to 2 minutes of video (at least 3 topics), and split different technologies or ideas into their own topics
(a topic is a subject such as "MapReduce", "HDFS" or "Hurricane Sandy case", not a Bloom level).
"skip" is true ONLY when the whole part is an intro, outro, ad or subscribe request, and then the topic is
"Intro/Outro". A part that contains lecture content or an in-video quiz question is never skipped, even if
it ends with an outro; give it the topic of that content (for example "HDFS quiz").
Return JSON: {"items": [{"id": "<chunk id>", "level": "<one level>", "topic": "<topic>", "confidence": 0.0-1.0,
"reason": "<one short sentence>", "skip": <true for intros, outros, ads, subscribe requests>}]}"""

CLASSIFY_SCHEMA = {
    "type": "OBJECT",
    "properties": {"items": {"type": "ARRAY", "items": {
        "type": "OBJECT",
        "properties": {"id": {"type": "STRING"}, "level": {"type": "STRING"},
                       "topic": {"type": "STRING"}, "confidence": {"type": "NUMBER"}, "reason": {"type": "STRING"},
                       "skip": {"type": "BOOLEAN"}},
        "required": ["id", "level", "topic", "confidence", "reason", "skip"]}}},
    "required": ["items"],
}

QUIZ_SYSTEM = """You write multiple-choice questions for students who watched a lecture video.
Use ONLY the numbered video parts given. Never use outside facts. Speech is ASR and slides are OCR, so
silently fix obvious recognition errors, and do not build a question on text that looks garbled.
Each question has exactly 4 options, exactly one correct, three plausible distractors of similar length.
The correct option must not be the longest one by a clear margin, and do not use "all of the above".
Extra rules:
- Do NOT build a question on numbers, names or sentences that look garbled, repeated or inconsistent between
  speech and slide. Skip such material.
- Distractors must be plausible, on the same topic, and clearly wrong only to someone who did not learn the
  content. Never use nonsense words or jokes as options.
- For the levels apply, analyze, evaluate and create, write a NEW short scenario or comparison. Do not just
  repeat an example or a quiz that already appears in the video.
- A question whose answer is just a term already written in the question is too easy. Ask something that
  needs the idea, not the word.
- The question and the explanation must agree on every number, unit and name.
- Only use a number if it appears clearly in the slide text. Prefer ideas over statistics.
- Never refer to options by letter in the explanation; quote their words instead.
- Each question must stand alone; do not refer to "Part 1" or "the slide".
- Double-check that the option at answer_index is really the correct one and that the explanation agrees.
Write a short explanation of why the answer is right. List the part numbers you used in "used_parts".
Return JSON: {"questions": [{"question": str, "options": [str, str, str, str],
"answer_index": 0-3, "explanation": str, "used_parts": [int]}]}"""

QUIZ_SCHEMA = {
    "type": "OBJECT",
    "properties": {"questions": {"type": "ARRAY", "items": {
        "type": "OBJECT",
        "properties": {"question": {"type": "STRING"},
                       "options": {"type": "ARRAY", "items": {"type": "STRING"}},
                       "answer_index": {"type": "INTEGER"},
                       "explanation": {"type": "STRING"},
                       "used_parts": {"type": "ARRAY", "items": {"type": "INTEGER"}}},
        "required": ["question", "options", "answer_index", "explanation", "used_parts"]}}},
    "required": ["questions"],
}


SOLVE_SYSTEM = """You are a student who watched a lecture video. Answer the multiple-choice question using ONLY
the numbered video parts and basic logic. Answer every question. Return JSON:
{"answers": [{"q": <question number>, "answer_index": 0-3, "supported": true/false}]}.
"supported" is false if the parts do not clearly support any single option; then still give your best guess."""

SOLVE_SCHEMA = {
    "type": "OBJECT",
    "properties": {"answers": {"type": "ARRAY", "items": {
        "type": "OBJECT",
        "properties": {"q": {"type": "INTEGER"}, "answer_index": {"type": "INTEGER"},
                       "supported": {"type": "BOOLEAN"}},
        "required": ["q", "answer_index", "supported"]}}},
    "required": ["answers"],
}


def load_chunks(path):
    chunks = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            chunks.append(json.loads(line))
    if not chunks:
        sys.exit(f"No chunks in {path}")
    return chunks


def chunk_text(c):
    speech = (c.get("speech_text") or "").strip()
    slide = (c.get("slide_text") or "").strip()
    if c.get("vision_text"):                                         # screenshots read by Gemini (read_frames.py)
        slide = f"{slide} {c['vision_text']}".strip()
    words = speech.lower().split()
    if len(words) >= 20 and len(set(words)) / len(words) < 0.35:   # looping ASR garbage
        speech = "(speech recognition failed here; rely on the slide text)"
    return f"Slide: {slide}\nSpeech: {speech}"


def classify(llm, chunks, batch=15):
    """Return {chunk id: {level, topic, confidence, reason, skip}}."""
    out = {}
    known = []                                             # topics seen so far (kept consistent across batches)
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        user = "\n\n".join(f"[id: {c['id']} | {mmss(c['start'])}-{mmss(c['end'])}]\n{chunk_text(c)}"
                           for c in part)
        if known:
            user = ("Topics already used in earlier parts of this video (reuse one exactly if it fits): "
                    + "; ".join(known) + "\n\n" + user)
        reply = llm.json(CLASSIFY_SYSTEM, user, CLASSIFY_SCHEMA)
        for it in reply.get("items", []):
            level = str(it.get("level", "")).lower().strip()
            if level not in LEVELS:
                level = "understand"                       # safe default for a bad label
            topic = str(it.get("topic", "")).strip() or "General"
            if topic not in known:
                known.append(topic)
            out[it.get("id")] = {"level": level, "topic": topic,
                                 "confidence": float(it.get("confidence", 0.5)),
                                 "reason": it.get("reason", ""),
                                 "skip": bool(it.get("skip", False))}
    for c in chunks:                                       # anything the model forgot
        out.setdefault(c["id"], {"level": "understand", "topic": "General", "confidence": 0.0,
                                 "reason": "not labelled by the model", "skip": False})
    return out


def topic_ranges(chunks, labels):
    """Group neighbouring chunks with the same topic: [{topic, start, end, chunks}] (outros excluded)."""
    rows = []
    for c in chunks:
        lb = labels[c["id"]]
        if lb["skip"]:
            continue
        if rows and rows[-1]["topic"] == lb["topic"]:
            rows[-1]["end"] = c["end"]
            rows[-1]["chunks"].append(c["id"])
        else:
            rows.append({"topic": lb["topic"], "start": c["start"], "end": c["end"], "chunks": [c["id"]]})
    return rows


def pick_chunks(chunks, labels, level, max_parts=3, topic_use=None, chunk_use=None):
    """Chunks to write questions from.
    - Chunks of the wanted level if the video has any, else the closest levels (flagged as extension).
    - Picked in turns from different topics, topics used least so far first, so the questions do not
      all come from one topic. topic_use / chunk_use count what earlier levels already used."""
    topic_use = topic_use if topic_use is not None else collections.Counter()
    chunk_use = chunk_use if chunk_use is not None else collections.Counter()
    usable = [c for c in chunks if not labels[c["id"]]["skip"]]
    exact = [c for c in usable if labels[c["id"]]["level"] == level]
    idx = LEVELS.index(level)
    if exact:
        pool, extension, limit = exact, False, max_parts + 1
    else:                                                  # nearest levels first, then time order
        pool = sorted(usable, key=lambda c: (abs(LEVELS.index(labels[c["id"]]["level"]) - idx), c["start"]))
        extension, limit = True, max_parts
    by_topic = {}
    for pos, c in enumerate(pool):
        by_topic.setdefault(labels[c["id"]]["topic"], []).append((chunk_use[c["id"]], pos, c))
    for t in by_topic:
        by_topic[t].sort(key=lambda x: (x[0], x[1]))       # least used chunk of the topic first
    order = sorted(by_topic, key=lambda t: (topic_use[t], by_topic[t][0][1]))
    picked = []
    while len(picked) < limit and any(by_topic.values()):
        for t in order:
            if by_topic[t] and len(picked) < limit:
                picked.append(by_topic[t].pop(0)[2])
    picked.sort(key=lambda c: c["start"])
    return picked, extension


def make_questions(llm, chunks, labels, level, n, lang, verify=True, topic_use=None, chunk_use=None):
    parts, extension = pick_chunks(chunks, labels, level, topic_use=topic_use, chunk_use=chunk_use)
    if topic_use is not None and chunk_use is not None:    # remember what this level used
        for c in parts:
            topic_use[labels[c['id']]['topic']] += 1
            chunk_use[c['id']] += 1
    context = "\n\n".join(f"[Part {k} | {mmss(c['start'])}-{mmss(c['end'])} | topic: {labels[c['id']]['topic']}]\n{chunk_text(c)}"
                          for k, c in enumerate(parts, 1))
    lang_rule = ("Write everything in Traditional Chinese (Taiwan)." if lang == "zh"
                 else "Write everything in English.")
    extra = ("\nThe video has no part at this level. Use the parts as material and write questions "
             "that still need this level of thinking. Do not write 'according to the video' in the question.") if extension else ""
    user = (f"Video parts:\n\n{context}\n\nBloom level: {level} ({LEVEL_ZH[level]}).\n"
            f"Question style: {LEVEL_RULE[level]}\nUseful verbs: {LEVEL_VERBS[level]}.{extra}\n"
            f"If the parts cover different topics, write each question about a different topic.\n"
            f"{lang_rule}\nWrite {n + 1 if verify else n} question(s).")
    reply = llm.json(QUIZ_SYSTEM, user, QUIZ_SCHEMA)
    valid = []
    for q in reply.get("questions", []):
        opts = q.get("options", [])
        ai = q.get("answer_index", -1)
        if len(opts) == 4 and isinstance(ai, int) and 0 <= ai < 4:
            valid.append(q)                                # malformed questions are dropped here
    solved = {}
    if verify and valid:                                   # ONE independent solve call for the whole level
        block = "\n\n".join(f"Question {k}: {q['question']}\n"
                             + "\n".join(f"{'ABCD'[i]}. {o}" for i, o in enumerate(q["options"]))
                             for k, q in enumerate(valid, 1))
        try:
            reply2 = llm.json(SOLVE_SYSTEM, f"Video parts:\n\n{context}\n\n{block}", SOLVE_SCHEMA)
            solved = {a.get("q"): a for a in reply2.get("answers", [])}
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                raise                                      # quota problem: let main() save progress and stop
            print(f"  answer check failed ({level}): {str(e)[:80]}; keeping questions unchecked")
            solved = None
    questions = []
    for k, q in enumerate(valid, 1):
        opts, ai = q["options"], q["answer_index"]
        if verify and solved is not None:
            a = solved.get(k, {})
            if a.get("answer_index") != ai or not a.get("supported", False):
                print(f"  dropped one {level} question (failed answer check): {q['question'][:60]}")
                continue
        order = list(range(4))                             # shuffle options: the model likes to put the key at A or B
        random.Random(zlib.crc32(q["question"].encode("utf-8"))).shuffle(order)
        opts, ai = [opts[i] for i in order], order.index(ai)
        srcs = [parts[k - 1] for k in q.get("used_parts", []) if 1 <= k <= len(parts)]
        questions.append({
            "level": level, "level_zh": LEVEL_ZH[level], "extension": extension,
            "topic": labels[srcs[0]["id"]]["topic"] if srcs else "",
            "question": q["question"], "options": opts, "answer_index": ai,
            "explanation": q.get("explanation", ""),
            "sources": [{"video": c.get("video"), "start": c["start"], "end": c["end"],
                         "time": f"{mmss(c['start'])}-{mmss(c['end'])}"} for c in srcs],
        })
    return questions[:n]


def to_markdown(questions):
    lines = ["# Quiz", ""]
    num = 0
    for q in questions:
        num += 1
        tag = " (extension: not directly in the video)" if q["extension"] else ""
        topic = f" | {q['topic']}" if q.get("topic") else ""
        lines.append(f"## Q{num} [{q['level']} / {q['level_zh']}{topic}]{tag}")
        lines.append(q["question"])
        lines.append("")
        for i, o in enumerate(q["options"]):
            lines.append(f"- {'ABCD'[i]}. {o}")
        lines.append("")
        lines.append(f"**Answer: {'ABCD'[q['answer_index']]}**  {q['explanation']}")
        if q["sources"]:
            lines.append("Source: " + ", ".join(f"{s['video']} {s['time']}" for s in q["sources"]))
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Bloom-level multiple-choice quiz generator")
    ap.add_argument("--chunks", default=str(ROOT / "output" / "chunks.jsonl"))
    ap.add_argument("--level", choices=LEVELS + ["all"], default="all")
    ap.add_argument("--n", type=int, default=2, help="questions per level")
    ap.add_argument("--lang", choices=["en", "zh"], default="en", help="language of the questions")
    ap.add_argument("--out", default=str(ROOT / "output"))
    ap.add_argument("--classify-only", action="store_true")
    ap.add_argument("--reuse-levels", action="store_true",
                    help="reuse bloom_levels.json from an earlier run (saves one Gemini call)")
    ap.add_argument("--no-verify", action="store_true", help="skip the answer check (faster, less reliable)")
    ap.add_argument("--model", default=None, help="Gemini model name (default: gemini_model in settings.json)")
    args = ap.parse_args()

    if not load_api_key():
        sys.exit("Gemini key not found: put it in gemini_key.txt or set GEMINI_API_KEY.")
    llm = Gemini(args.model or load_settings(ROOT / "settings.json")["gemini_model"])
    chunks = load_chunks(args.chunks)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    levels_file = out / "bloom_levels.json"
    labels = None
    if args.reuse_levels and levels_file.exists():
        saved = json.loads(levels_file.read_text(encoding="utf-8"))
        if all(c["id"] in saved and "topic" in saved[c["id"]] for c in chunks):
            labels = saved
            print("Reusing bloom_levels.json (no Gemini call for step 1)")
        else:
            print("bloom_levels.json is from an older version (no topics): labelling again")
    if labels is None:
        labels = classify(llm, chunks, batch=15)
        levels_file.write_text(
            json.dumps({c["id"]: {**labels[c["id"]], "start": c["start"], "end": c["end"]}
                        for c in chunks}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Bloom level and topic of each chunk:")
    for c in chunks:
        lb = labels[c["id"]]
        mark = " (skip)" if lb["skip"] else ""
        print(f"  {mmss(c['start'])}-{mmss(c['end'])}  {lb['level']:<10} {lb['confidence']:.2f}{mark}  [{lb['topic']}]  {lb['reason']}")
    rows = topic_ranges(chunks, labels)
    (out / "topics.json").write_text(json.dumps(
        [{**r, "time": f"{mmss(r['start'])}-{mmss(r['end'])}"} for r in rows], ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nTopics of the video:")
    for r in rows:
        print(f"  {mmss(r['start'])}-{mmss(r['end'])}  {r['topic']}")
    print()
    if args.classify_only:
        return

    levels = LEVELS if args.level == "all" else [args.level]
    quiz_file = out / "quiz.json"
    questions = []
    if args.level != "all" and quiz_file.exists():         # keep other levels from earlier runs
        questions = [q for q in json.loads(quiz_file.read_text(encoding="utf-8")) if q["level"] not in levels]

    def save():
        order = {lv: i for i, lv in enumerate(LEVELS)}
        questions.sort(key=lambda q: order[q["level"]])
        quiz_file.write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "quiz.md").write_text(to_markdown(questions), encoding="utf-8")

    topic_use, chunk_use = collections.Counter(), collections.Counter()
    for lv in levels:
        try:
            qs = make_questions(llm, chunks, labels, lv, args.n, args.lang, verify=not args.no_verify,
                                topic_use=topic_use, chunk_use=chunk_use)
        except Exception as e:
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                save()
                print(f"\nStopped at level '{lv}': Gemini quota is used up ({msg[:90]}...).")
                print(f"Saved {len(questions)} questions so far. Later, run only the missing levels with "
                      f"--level <name> --reuse-levels, or use another --model (each model has its own quota).")
                return
            raise
        print(f"{lv}: {len(qs)} question(s)")
        questions += qs
        save()                                             # progress is never lost
    print(f"Saved {len(questions)} questions to {out / 'quiz.md'} and quiz.json")


if __name__ == "__main__":
    main()
