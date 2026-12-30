import sys

import numpy as np


class SemanticCache:
    """Remembers past questions and reuses answers for similar ones."""

    def __init__(self, threshold=0.8, max_size=500):
        self.threshold = threshold
        self.max_size = max_size
        self.embeddings = []
        self.results = []
        self.hits = 0
        self.misses = 0

    def lookup(self, embedding):
        """Return (saved result or None, similarity to the closest past question)."""
        best_score = 0.0
        if self.embeddings:
            scores = np.array(self.embeddings) @ embedding
            best = int(scores.argmax())
            best_score = float(scores[best])
            if best_score >= self.threshold:
                self.hits += 1
                return self.results[best], best_score
        self.misses += 1
        return None, best_score

    def add(self, embedding, result):
        """Remember a question and its result."""
        if len(self.embeddings) >= self.max_size:  # full: forget the oldest
            self.embeddings.pop(0)
            self.results.pop(0)
        self.embeddings.append(embedding)
        self.results.append(result)

    def stats(self):
        total = self.hits + self.misses
        hit_rate = self.hits / total if total else 0.0
        return {"hits": self.hits, "misses": self.misses, "hit_rate": hit_rate}


if __name__ == "__main__":
    from search import embed, search

    cache = SemanticCache()
    for question in sys.argv[1:]:
        embedding = embed(question)
        result, score = cache.lookup(embedding)
        label = "HIT " if result else "MISS"
        if result is None:
            result = search(embedding)
            cache.add(embedding, result)
        print(f"{label} {score:.2f}  {question}  ->  {result[0][1]['title']}")
    print(cache.stats())
