SHORT_QUERY_WORDS = 2             # queries with this many words or fewer are "short"
SHORT_QUERY_EXTRA_DISTANCE = 0.15  # extra distance allowed for short queries


def is_short(question):
    return len(question.split()) <= SHORT_QUERY_WORDS


def expand_query(question):
    """Turn a bare word into a question, which matches the video text better."""
    if is_short(question):
        return f"What does the video say about {question}?"
    return question


def keyword_filter(question):
    """Chroma document filter: the text contains the word (any common capitalization)."""
    variants = {question, question.lower(), question.upper(),
                question.capitalize(), question.title()}
    conditions = [{"$contains": v} for v in sorted(variants)]
    return conditions[0] if len(conditions) == 1 else {"$or": conditions}


def _parts(result, method):
    parts = []
    for i in range(len(result["ids"][0])):
        parts.append({
            "meta": result["metadatas"][0][i],
            "text": result["documents"][0][i],
            "distance": result["distances"][0][i],
            "method": method,  # "keyword" = the word appears in the text, "vector" = by meaning
        })
    return parts


def retrieve(collection, embedder, question, top_k=3, max_distance=0.95):
    """
    Return the best matching video parts.
    max_distance=None keeps every result (used by search.py for checking).
    """
    short = is_short(question)
    vector = embedder.encode([expand_query(question)], normalize_embeddings=True)[0].tolist()
    n = max(1, min(top_k, collection.count()))

    if short:
        try:
            result = collection.query(query_embeddings=[vector], n_results=n,
                                      where_document=keyword_filter(question))
            parts = _parts(result, "keyword")
            if parts:
                return parts  # the word really appears in these parts: trust them
        except Exception as e:
            print(f"(keyword search skipped: {e})")

    result = collection.query(query_embeddings=[vector], n_results=n)
    parts = _parts(result, "vector")
    if max_distance is None:
        return parts
    limit = max_distance + (SHORT_QUERY_EXTRA_DISTANCE if short else 0)
    return [p for p in parts if p["distance"] <= limit]
