from threading import Lock

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from cache import SemanticCache
from clustering import fuzzy_c_means
from search import documents, embed, embeddings, search

app = FastAPI(title="Semantic Search API")
cache = SemanticCache()
lock = Lock()  # lets one search use the cache at a time

# Group the articles once, when the server starts
runs = [fuzzy_c_means(embeddings, seed=s) for s in range(20)]
centres, shares, spread = min(runs, key=lambda run: run[2])

# Name each group after a typical article (by id), because the group order can change
TYPICAL = {"Personal": 11, "Economy": 13, "AI": 2, "World news": 16}
rows = {doc["id"]: row for doc, row in zip(documents, shares)}
columns = {name: rows[doc_id].argmax() for name, doc_id in TYPICAL.items()}
groups = {
    doc_id: {name: round(float(row[column]), 3) for name, column in columns.items()}
    for doc_id, row in rows.items()
}


class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=2, max_length=300)
    k: int = Field(default=3, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "documents": len(documents)}


@app.get("/documents")
def list_documents():
    return [{**doc, "groups": groups[doc["id"]]} for doc in documents]


@app.get("/cache/stats")
def cache_stats():
    return cache.stats()


@app.post("/search")
def search_articles(request: SearchRequest):
    embedding = embed(request.question)
    with lock:
        saved, similarity = cache.lookup(embedding)
        hit = saved is not None
        if not hit:
            results = [
                {"score": round(score, 3), **doc, "groups": groups[doc["id"]]}
                for score, doc in search(embedding, k=10)
            ]
            saved = {"question": request.question, "results": results}
            cache.add(embedding, saved)
    return {
        "question": request.question,
        "cache": "HIT" if hit else "MISS",
        "matched_question": saved["question"] if hit else None,
        "similarity": round(similarity, 3),
        "results": saved["results"][: request.k],
    }
