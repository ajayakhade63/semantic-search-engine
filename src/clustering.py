import json
import sys
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def fuzzy_c_means(points, groups=4, m=1.2, rounds=100, seed=0):
    """Return the group centres and how much each point belongs to each group."""
    rng = np.random.default_rng(seed)
    # Start with random articles as the group centres
    centres = points[rng.choice(len(points), groups, replace=False)]

    for _ in range(rounds):
        # Step 1: squared distance from every article to every centre
        distances = ((points[:, None] - centres[None]) ** 2).sum(axis=2) + 1e-9
        # Step 2: closer centre = bigger share, and each article's shares add up to 1
        nearest = distances.min(axis=1, keepdims=True)
        closeness = (nearest / distances) ** (1 / (m - 1))
        shares = closeness / closeness.sum(axis=1, keepdims=True)
        # Step 3: move each centre to the weighted average of its articles
        weights = shares ** m
        centres = (weights.T @ points) / weights.sum(axis=0)[:, None]

    spread = (weights * distances).sum()  # lower = tighter groups
    return centres, shares, spread


if __name__ == "__main__":
    documents = json.loads((DATA_DIR / "documents.json").read_text(encoding="utf-8"))
    embeddings = np.load(DATA_DIR / "embeddings.npy")

    m = float(sys.argv[1]) if len(sys.argv) > 1 else 1.2

    # Try 20 random starts and keep the tightest result
    results = [fuzzy_c_means(embeddings, m=m, seed=s) for s in range(20)]
    centres, shares, spread = min(results, key=lambda result: result[2])

    print(f"Fuzziness m = {m}. Share of each article in groups 1 to 4:")
    for doc, row in zip(documents, shares):
        print("  ".join(f"{share:4.0%}" for share in row), "", doc["title"])
