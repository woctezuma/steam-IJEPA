"""Cosine similarity utilities for comparing image embeddings."""

import numpy as np


def cosine_similarity_matrix(features: np.ndarray) -> np.ndarray:
    """Compute the pairwise cosine similarity matrix of a feature matrix.

    Args:
        features: Array of shape (n, d) where each row is an embedding.

    Returns:
        Array of shape (n, n) with cosine similarities in [-1, 1].
    """
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2:
        raise ValueError(f"Expected a 2D array, got shape {features.shape}")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normalized = features / norms
    return normalized @ normalized.T


def top_k_matches(
    similarity: np.ndarray,
    query_index: int,
    k: int = 5,
    exclude_self: bool = True,
) -> list[tuple[int, float]]:
    """Return the top-k most similar items to a query index.

    Args:
        similarity: Square similarity matrix of shape (n, n).
        query_index: Row index of the query item.
        k: Number of matches to return.
        exclude_self: Whether to exclude the query itself from results.

    Returns:
        List of (index, similarity_score) tuples sorted by descending similarity.
    """
    similarity = np.asarray(similarity)
    if similarity.ndim != 2 or similarity.shape[0] != similarity.shape[1]:
        raise ValueError("similarity must be a square 2D array")
    if not 0 <= query_index < similarity.shape[0]:
        raise ValueError(f"query_index {query_index} out of bounds for size {similarity.shape[0]}")

    scores = similarity[query_index].copy()
    if exclude_self:
        scores[query_index] = -np.inf
    k = min(k, len(scores) - (1 if exclude_self else 0))
    top_indices = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in top_indices]
