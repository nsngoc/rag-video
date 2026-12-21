import argparse
import json
import math
import random
import zlib
import sys
from pathlib import Path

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
Return JSON: {"items": [{"id": "<chunk id>", "level": "<one level>", "confidence": 0.0-1.0,
"reason": "<one short sentence>", "skip": <true for intros, outros, ads, subscribe requests>}]}"""

CLASSIFY_SCHEMA = {
    "type": "OBJECT",
    "properties": {"items": {"type": "ARRAY", "items": {
        "type": "OBJECT",
        "properties": {"id": {"type": "STRING"}, "level": {"type": "STRING"},
                       "confidence": {"type": "NUMBER"}, "reason": {"type": "STRING"},
                       "skip": {"type": "BOOLEAN"}},
        "required": ["id", "level", "confidence", "reason", "skip"]}}},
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
    words = speech.lower().split()
    if len(words) >= 20 and len(set(words)) / len(words) < 0.35:   # looping ASR garbage
        speech = "(speech recognition failed here; rely on the slide text)"
    return f"Slide: {slide}\nSpeech: {speech}"


def classify(llm, chunks, batch=15):
    """Return {chunk id: {level, confidence, reason, skip}}."""
    out = {}
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        user = "\n\n".join(f"[id: {c['id']} | {mmss(c['start'])}-{mmss(c['end'])}]\n{chunk_text(c)}"
                           for c in part)
        reply = llm.json(CLASSIFY_SYSTEM, user, CLASSIFY_SCHEMA)
        for it in reply.get("items", []):
            level = str(it.get("level", "")).lower().strip()
            if level not in LEVELS:
                level = "understand"                       # safe default for a bad label
            out[it.get("id")] = {"level": level,
                                 "confidence": float(it.get("confidence", 0.5)),
                                 "reason": it.get("reason", ""),
                                 "skip": bool(it.get("skip", False))}
    for c in chunks:                                       # anything the model forgot
        out.setdefault(c["id"], {"level": "understand", "confidence": 0.0,
                                 "reason": "not labelled by the model", "skip": False})
    return out


def pick_chunks(chunks, labels, level, max_parts=3):
    """Chunks of this level. If there are none, take the closest levels but spread the picks over the
    whole video (and shift them per level) so different levels do not all reuse the first chunks."""
    usable = [c for c in chunks if not labels[c["id"]]["skip"]]
    exact = [c for c in usable if labels[c["id"]]["level"] == level]
    if exact:
        return exact[:max_parts + 1], False
    idx = LEVELS.index(level)
    groups = {}
    for c in usable:                                       # group by distance from the wanted level
        groups.setdefault(abs(LEVELS.index(labels[c["id"]]["level"]) - idx), []).append(c)
    picked = []
    for d in sorted(groups):
        g = groups[d]                                      # already in time order
        step = max(1, len(g) // max_parts)
        while math.gcd(step, len(g)) != 1 and step < len(g):
            step += 1                                      # a step that does not repeat the same spots
        for k in range(min(max_parts, len(g))):
            c = g[(idx * 2 + k * step) % len(g)]           # start spot shifts with the level
            if c not in picked and len(picked) < max_parts:
                picked.append(c)
        if len(picked) >= max_parts:
            break
    picked.sort(key=lambda c: c["start"])
    return picked, True


def make_questions(llm, chunks, labels, level, n, lang, verify=True):
    parts, extension = pick_chunks(chunks, labels, level)
    context = "\n\n".join(f"[Part {k} | {mmss(c['start'])}-{mmss(c['end'])}]\n{chunk_text(c)}"
                          for k, c in enumerate(parts, 1))
    lang_rule = ("Write everything in Traditional Chinese (Taiwan)." if lang == "zh"
                 else "Write everything in English.")
    extra = ("\nThe video has no part at this level. Use the parts as material and write questions "
             "that still need this level of thinking. Do not write 'according to the video' in the question.") if extension else ""
    user = (f"Video parts:\n\n{context}\n\nBloom level: {level} ({LEVEL_ZH[level]}).\n"
            f"Question style: {LEVEL_RULE[level]}\nUseful verbs: {LEVEL_VERBS[level]}.{extra}\n"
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
        lines.append(f"## Q{num} [{q['level']} / {q['level_zh']}]{tag}")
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
        if all(c["id"] in saved for c in chunks):
            labels = saved
            print("Reusing bloom_levels.json (no Gemini call for step 1)")
    if labels is None:
        labels = classify(llm, chunks, batch=15)
        levels_file.write_text(
            json.dumps({c["id"]: {**labels[c["id"]], "start": c["start"], "end": c["end"]}
                        for c in chunks}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Bloom level of each chunk:")
    for c in chunks:
        lb = labels[c["id"]]
        mark = " (skip)" if lb["skip"] else ""
        print(f"  {mmss(c['start'])}-{mmss(c['end'])}  {lb['level']:<10} {lb['confidence']:.2f}{mark}  {lb['reason']}")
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

    for lv in levels:
        try:
            qs = make_questions(llm, chunks, labels, lv, args.n, args.lang, verify=not args.no_verify)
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
