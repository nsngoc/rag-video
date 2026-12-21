import argparse
import json
import sys

from rag import VideoRAG, format_result

parser = argparse.ArgumentParser()
parser.add_argument("--db", help="Chroma folder (default: library/chroma_db, else output/chroma_db)")
parser.add_argument("--video", help="only these videos, comma-separated")
parser.add_argument("-q", "--question", help="ask one question and exit")
parser.add_argument("--json", action="store_true", help="print the full result as JSON")
args = parser.parse_args()

try:
    rag = VideoRAG(args.db)
except RuntimeError as e:
    sys.exit(str(e))

videos = args.video.split(",") if args.video else None
print(f"Database: {rag.db_dir}  ({len(rag.videos)} videos: {', '.join(rag.videos)})")
print(f"Gemini model: {rag.s['gemini_model']}   re-ranker: "
      f"{'on' if rag.retriever.reranker else 'off'}")


def run(question):
    r = rag.ask(question, videos)
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return
    print("\n" + format_result(r, show_video=len(rag.videos) > 1))
    if r["error"]:
        print(f"\n({r['error']})")
    print(f"\n[檢索 {r['retrieve_ms']} ms, Gemini {r['llm_ms']} ms, 讀了 {len(r['parts'])} 段]")


if args.question:
    run(args.question)
    sys.exit()

while True:
    try:
        question = input("\nQuestion (empty to quit): ").strip()
    except EOFError:
        break
    if not question:
        break
    run(question)
