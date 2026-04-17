"""Semantic (embedding-based) similarity features."""
from __future__ import annotations

from packages.models.model_store import get_embedder


def semantic_cosine_batch(query: str, candidates: list[str]) -> list[float]:
    """Compute cosine similarities between *query* and each candidate in one batch.

    Uses the loaded SentenceTransformer embedder. Returns a list of floats
    in ``[0, 1]`` (assuming normalised embeddings).
    """
    if not candidates:
        return []

    model = get_embedder()

    qv = model.encode([query], normalize_embeddings=True)
    cv = model.encode(candidates, normalize_embeddings=True, batch_size=64)

    sims = (cv @ qv.T).reshape(-1)
    return [float(x) for x in sims]
