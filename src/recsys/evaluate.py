"""Evaluation metrics: rating accuracy (RMSE/MAE) and top-N ranking quality."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .behavior import ratings_to_signals
from .hybrid import HybridRecommender


def rmse(pred, true) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(true)) ** 2)))


def mae(pred, true) -> float:
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(true))))


def rating_metrics(cf, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    y = test["rating"].values
    mu = train["rating"].mean()
    item_mean = train.groupby("i")["rating"].mean().reindex(range(cf.Q.shape[0])).fillna(mu).values
    rows = {
        "Global mean": np.full(len(y), mu),
        "Item mean": item_mean[test["i"].values],
        "Matrix factorization (ALS)": cf.predict(test["u"].values, test["i"].values),
    }
    return pd.DataFrame([{"model": k, "RMSE": rmse(v, y), "MAE": mae(v, y)} for k, v in rows.items()])


# Single-signal baselines are the hybrid with one weight set to 1.
METHODS = {
    "Popularity": {"pop": 1.0},
    "ALS (rank by predicted rating)": {"als": 1.0},
    "Item-kNN CF": {"knn": 1.0},
    "Content-based": {"content": 1.0},
    "Hybrid": None,  # recommender's own weights
}


def _ranking(top: np.ndarray, relevant: set, k: int) -> tuple[float, float, float]:
    hits = np.array([1.0 if i in relevant else 0.0 for i in top[:k]])
    prec = hits.sum() / k
    rec = hits.sum() / min(len(relevant), k)
    dcg = (hits / np.log2(np.arange(2, k + 2))).sum()
    idcg = (1 / np.log2(np.arange(2, min(len(relevant), k) + 2))).sum()
    return prec, rec, dcg / idcg


def ranking_metrics(rec: HybridRecommender, R_train: sp.csr_matrix, test: pd.DataFrame,
                    n_users: int = 2000, k: int = 10, new_user_ratings: int | None = None,
                    seed: int = 0) -> pd.DataFrame:
    """Precision/Recall/NDCG@k. Relevant = held-out book rated >= 4.

    new_user_ratings=None : evaluate known users (their trained CF factors).
    new_user_ratings=5    : simulate a NEW user who gave only 5 ratings in the app
                            (fold-in), to measure cold-start quality.
    """
    rng = np.random.default_rng(seed)
    rel = test[test["rating"] >= 4].groupby("u")["i"].apply(set)
    users = rng.choice(rel.index.values, size=min(n_users, len(rel)), replace=False)
    methods = list(METHODS)
    acc = {m: [] for m in methods}
    seen_items = {m: set() for m in methods}
    for u in users:
        s, e = R_train.indptr[u], R_train.indptr[u + 1]
        items, ratings = R_train.indices[s:e], R_train.data[s:e]
        exclude = set(items.tolist())
        if new_user_ratings is not None:
            pick = rng.choice(len(items), size=min(new_user_ratings, len(items)), replace=False)
            items, ratings = items[pick], ratings[pick]
            uidx = None
        else:
            uidx = u
        sig = ratings_to_signals(items, ratings)
        relevant = rel[u]
        comp = rec.components(sig, user_index=uidx)
        for m in methods:
            w = METHODS[m] or rec.weights
            scores = sum(w.get(c, 0.0) * comp[c] for c in ("knn", "content", "als", "pop"))
            top = rec.top_n(scores, exclude, k)
            acc[m].append(_ranking(top, relevant, k))
            seen_items[m].update(top.tolist())
    n_items = len(rec.books)
    return pd.DataFrame([
        {"model": m, f"Precision@{k}": np.mean([a[0] for a in acc[m]]),
         f"Recall@{k}": np.mean([a[1] for a in acc[m]]),
         f"NDCG@{k}": np.mean([a[2] for a in acc[m]]),
         "Coverage": len(seen_items[m]) / n_items}
        for m in methods
    ])
