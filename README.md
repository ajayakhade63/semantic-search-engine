# Semantic Search with Fuzzy Clustering and a Semantic Cache

Search a small set of articles by **meaning**, not just by matching words. The app finds the closest articles, shows how strongly each one belongs to every topic, and reuses earlier answers when a new question means nearly the same thing.

**[Try the live app](https://web-production-19ad5590.up.railway.app)** (the first visit can take up to a minute if the app is asleep)

![The app reusing a saved answer for a reworded question](docs/screenshot.png)

## What it does

- **Semantic search:** each article and question becomes a 384-number embedding (`all-MiniLM-L6-v2`), and FAISS finds the closest matches by cosine similarity.
- **Fuzzy clustering:** a NumPy implementation of Fuzzy C-Means gives every article a share in four topic groups, instead of forcing it into one.
- **Semantic cache:** if a new question is at least 0.80 similar to an earlier one, the saved answer is reused. Hits, misses and the hit rate are tracked.
- **API and web page:** a FastAPI backend with input validation, and a Streamlit page that talks to it.
- **Docker:** one image and two containers, started with a single command.

## How it works

```mermaid
flowchart LR
    U[Browser] --> W[Streamlit page :8501]
    W -->|POST /search| A[FastAPI :8000]
    A --> E[Embed the question]
    E --> C{Similar question<br/>in the cache?}
    C -->|HIT| R[Reuse the saved results]
    C -->|MISS| F[FAISS search]
    F --> S[Save in the cache]
    S --> R2[Return new results]
```

The article groups are calculated once, when the API starts.

## Run it with Docker

You need [Docker](https://docs.docker.com/get-started/get-docker/).

```
git clone https://github.com/ajayakhade63/semantic-search-engine
cd semantic-search-engine
docker compose build
docker compose up -d
```

Open http://localhost:8501 for the app, or http://localhost:8000/docs for the API. The first build downloads several packages and the model, so it takes a few minutes.

To stop it, run `docker compose down`.

## Run it without Docker

Developed with Python 3.13 on Windows (PowerShell):

```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\embeddings.py
.\.venv\Scripts\python.exe -m uvicorn api:app --app-dir src
```

Then, in a second window:

```
.\.venv\Scripts\python.exe -m streamlit run src\app.py
```

## Deployment

The app runs on Railway as two services built from the same Dockerfile. `web` has the public link, and `api` can only be reached over the private network. Merging into `main` deploys the new version automatically.

## API

| Endpoint | What it returns |
|---|---|
| `POST /search` | The closest articles, their scores and groups, and whether it was a cache HIT or MISS |
| `GET /documents` | All articles with their group shares |
| `GET /cache/stats` | Hits, misses and hit rate |
| `GET /health` | Whether the API is running |

Example request to `POST /search` (`k` is the number of results, from 1 to 10):

```json
{"question": "how to grow my savings", "k": 3}
```

Shortened response:

```json
{
  "question": "how to grow my savings",
  "cache": "MISS",
  "matched_question": null,
  "similarity": 0.0,
  "results": [
    {
      "score": 0.473,
      "id": 11,
      "title": "How to Build a Monthly Budget",
      "groups": {"Personal": 0.873, "Economy": 0.069, "AI": 0.021, "World news": 0.038}
    }
  ]
}
```

## What I learned from testing

**Fuzziness needs tuning.** With `m = 2`, every article got 25% in every group, which says nothing. `m = 1.2` gave clear groups that still showed some overlap.

**A semantic cache can confuse opposites.** Opposite questions scored as high as real rewordings, so no single threshold separates them:

| Question pair | Similarity | Same meaning? |
|---|---|---|
| grow my savings / increase my savings | 0.86 | Yes |
| protect my passwords / keep hackers away from my passwords | 0.87 | Yes |
| interest rates go up / go down | 0.86 | No |
| turn on / turn off two-step verification | 0.90 | No |

I kept 0.80 because the app returns articles rather than written answers, and the page shows which earlier question was reused. An app that gives instructions would need a stricter design.

## Limits

- The dataset is 24 short practice articles, so the scores are examples and not a benchmark.
- The cache is held in memory. It keeps up to 500 questions and empties when the API restarts.

## Project structure

```
data/documents.json    the articles
src/embeddings.py      turns the articles into embeddings
src/search.py          FAISS index and search
src/clustering.py      Fuzzy C-Means
src/cache.py           semantic cache
src/api.py             FastAPI backend
src/app.py             Streamlit page
Dockerfile             image for both services
docker-compose.yml     runs the API and the page together
```
