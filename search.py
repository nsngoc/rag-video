import sys

DB_DIR = "output/chroma_db"
COLLECTION = "lecture_chunks"
MODEL_NAME = "BAAI/bge-m3"
TOP_K = 3  # how many results to show

import chromadb
from sentence_transformers import SentenceTransformer
from retrieval import retrieve

try:
    collection = chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)
except Exception:
    sys.exit("Database not found. Run build_db.py first.")

print("Loading BGE-M3...")
model = SentenceTransformer(MODEL_NAME, device="cpu")


def mmss(seconds):
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


while True:
    question = input("\nQuestion (empty to quit): ").strip()
    if not question:
        break

    parts = retrieve(collection, model, question, top_k=TOP_K, max_distance=None)
    for rank, p in enumerate(parts, start=1):
        meta = p["meta"]
        print(f"\n#{rank}  {mmss(meta['start'])} -> {mmss(meta['end'])}"
              f"   (distance {p['distance']:.3f}, {p['method']})")
        print(f"   slide : {meta['slide_text'][:80] or '(none)'}")
        print(f"   image : {meta['image']}")
        print(f"   text  : {p['text'][:200]}...")
