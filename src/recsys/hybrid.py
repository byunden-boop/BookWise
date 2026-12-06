"""Hybrid recommender: weighted sum of four standardised signals.

    score(book) = w_knn * z(item-kNN CF)        "readers who liked your books also liked it"
                + w_ct  * z(content similarity) "same genres / themes / author"
                + w_als * z(ALS predicted rating) "how many stars you would give it"
                + w_pop * z(popularity)         small prior, keeps results sensible

z() = z-score over all 10k books, so every signal has the same scale.
Default weights were chosen on the validation split (see notebooks/02_model_eval.ipynb).
With no user signal at all (cold start) only popularity is used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .behavior import Signals
from .cf import ALSModel
from .content import ContentModel
from .itemknn import ItemKNN

DEFAULT_WEIGHTS = {"knn": 0.5, "content": 0.3, "als": 0.2, "pop": 0.1}


def zscore(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x, dtype=float)


class HybridRecommender:
    def __init__(self, als: ALSModel, knn: ItemKNN, content: ContentModel, books: pd.DataFrame,
                 popularity: np.ndarray, weights: dict | None = None):
        self.als, self.knn, self.content, self.books = als, knn, content, books
        self.pop_z = zscore(np.asarray(popularity, dtype=float))
        self.weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
        self.n = len(books)

    # ------------------------------------------------------------------
    def components(self, sig: Signals, user_index: int | None = None) -> dict:
        """Standardised score of every book from every signal."""
        if user_index is not None:
            als = self.als.score_user(user_index)
        else:
            p, b = self.als.fold_in(sig.cf_items, sig.cf_ratings, sig.cf_weights)
            als = self.als.score_vector(p, b)
        prof = self.content.profile(sig.ct_items, sig.ct_weights)
        ct = self.content.score_profile(prof) if prof is not None else np.zeros(self.n)
        knn = self.knn.score(sig.ct_items, sig.ct_weights)
        return {"knn": zscore(knn), "content": zscore(ct), "als": zscore(als), "pop": self.pop_z,
                "als_pred": np.clip(als, 1, 5)}

    def score(self, sig: Signals, user_index: int | None = None, weights: dict | None = None) -> dict:
        w = self.weights if weights is None else weights
        if sig.empty and user_index is None:  # cold start
            return {"final": self.pop_z.copy(), "comp": None}
        comp = self.components(sig, user_index)
        final = sum(w.get(k, 0.0) * comp[k] for k in ("knn", "content", "als", "pop"))
        return {"final": final, "comp": comp}

    @staticmethod
    def top_n(scores: np.ndarray, exclude, n: int) -> np.ndarray:
        s = scores.astype(float).copy()
        if exclude:
            s[np.fromiter(exclude, dtype=int)] = -np.inf
        top = np.argpartition(-s, n)[:n]
        return top[np.argsort(-s[top])]

    # ------------------------------------------------------------------
    def recommend(self, sig: Signals, n: int = 10, user_index: int | None = None,
                  extra_exclude=()) -> pd.DataFrame:
        sc = self.score(sig, user_index=user_index)
        top = self.top_n(sc["final"], set(sig.exclude) | set(extra_exclude), n)
        out = self.books.iloc[top].copy()
        out["score"] = sc["final"][top]
        comp = sc["comp"]
        out["predicted_rating"] = comp["als_pred"][top] if comp is not None else np.nan
        out["reason"] = self._explain(top, sig, comp)
        return out

    def _explain(self, top: np.ndarray, sig: Signals, comp: dict | None) -> list[str]:
        if comp is None:
            return ["Popular and highly rated"] * len(top)
        pos = sig.ct_items[sig.ct_weights > 0]
        knn_c = self.knn.contributions(top, pos) if len(pos) else None
        ct_c = self.content.sim_to_items(top, pos) if len(pos) else None
        w = self.weights
        title = self.books.title
        reasons = []
        for r, i in enumerate(top):
            parts = {k: w[k] * comp[k][i] for k in ("knn", "content", "als")}
            best = max(parts, key=parts.get)
            if best == "knn" and knn_c is not None and knn_c[r].max() > 0:
                reasons.append(f"Readers who liked *{title.iat[pos[knn_c[r].argmax()]]}* also liked this")
            elif best == "content" and ct_c is not None and ct_c[r].max() > 0:
                reasons.append(f"Similar themes to *{title.iat[pos[ct_c[r].argmax()]]}*")
            elif best == "als":
                reasons.append(f"Matches your taste profile (predicted ★ {comp['als_pred'][i]:.1f})")
            else:
                reasons.append("Popular and highly rated")
        return reasons

    # ------------------------------------------------------------------
    def similar_books(self, i: int, n: int = 10) -> pd.DataFrame:
        idx, sim = self.content.similar(i, n)
        out = self.books.iloc[idx].copy()
        out["similarity"] = sim
        return out

    def also_liked(self, i: int, n: int = 10) -> pd.DataFrame:
        idx, sim = self.knn.also_liked(i, n)
        out = self.books.iloc[idx].copy()
        out["similarity"] = sim
        return out
