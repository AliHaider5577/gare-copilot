"""Ranking metrics. All take `rel`: a boolean array, True where the ranked document is relevant (best first)."""

from __future__ import annotations

import numpy as np


def precision_at(rel: np.ndarray, k: int) -> float:
    return float(np.mean(rel[:k])) if k else 0.0


def recall_at(rel: np.ndarray, k: int, n_relevant: int) -> float:
    return float(np.sum(rel[:k]) / n_relevant) if n_relevant else 0.0


def ndcg_at(rel: np.ndarray, k: int, n_relevant: int) -> float:
    """1.0 when every relevant document comes first; rewards relevant results near the top more."""
    gains = rel[:k].astype(float) / np.log2(np.arange(2, min(k, len(rel)) + 2))
    ideal = (1.0 / np.log2(np.arange(2, min(k, n_relevant) + 2))).sum()
    return float(gains.sum() / ideal) if ideal else 0.0


def overlap_at(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Share of the top-k results two rankings have in common (used for Italian vs English queries)."""
    return len(set(a[:k].tolist()) & set(b[:k].tolist())) / k
