import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# 1. Load the articles
documents = json.loads((DATA_DIR / "documents.json").read_text(encoding="utf-8"))
texts = [f"{doc['title']}. {doc['text']}" for doc in documents]

# 2. Load the model and turn each article into 384 numbers
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts, normalize_embeddings=True)
np.save(DATA_DIR / "embeddings.npy", embeddings)

print("Shape:", embeddings.shape)
print("First 5 numbers of article 1:", embeddings[0][:5])

# 3. Which articles are closest in meaning to this question?
question = "how to grow my savings"
question_embedding = model.encode([question], normalize_embeddings=True)
scores = model.similarity(question_embedding, embeddings)[0]

print("Question:", question)
for i in scores.argsort(descending=True)[:3]:
    print(f"{scores[i]:.2f}  {documents[i]['title']}")
