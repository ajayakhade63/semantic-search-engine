import json
import sys
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

documents = json.loads((DATA_DIR / "documents.json").read_text(encoding="utf-8"))
embeddings = np.load(DATA_DIR / "embeddings.npy")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Give all the article embeddings to FAISS
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)


def embed(question):
    """Turn a question into 384 numbers."""
    return model.encode([question], normalize_embeddings=True)[0]


def search(question_embedding, k=3):
    """Return the k articles closest in meaning to the question."""
    scores, positions = index.search(question_embedding.reshape(1, -1), k)
    return [(float(s), documents[p]) for s, p in zip(scores[0], positions[0])]


if __name__ == "__main__":
    for question in sys.argv[1:]:
        print("Question:", question)
        for score, doc in search(embed(question)):
            print(f"  {score:.2f}  {doc['title']}")
