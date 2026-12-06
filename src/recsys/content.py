"""Content-based model: describe each book by its tags and authors.

Feature vector of a book =
    TF-IDF of log(1 + tag count)              (genre / theme information)
  + author one-hot * author_weight            (same author => similar)
then each row is L2-normalised, so a dot product equals cosine similarity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize


class ContentModel:
    def __init__(self, author_weight: float = 0.5, n_neighbors: int = 50):
        self.author_weight = author_weight
        self.n_neighbors = n_neighbors

    def fit(self, books: pd.DataFrame, book_tags: pd.DataFrame) -> "ContentModel":
        n = len(books)
        # --- tags ---
        self.tag_names = np.array(sorted(book_tags["tag_name"].unique()))
        tag_id = {t: j for j, t in enumerate(self.tag_names)}
        T = sp.csr_matrix(
            (np.log1p(book_tags["count"].values.astype(float)),
             (book_tags["i"].values, book_tags["tag_name"].map(tag_id).values)),
            shape=(n, len(self.tag_names)),
        )
        T = TfidfTransformer(sublinear_tf=False).fit_transform(T)
        # --- authors (first listed author only; co-authors are often illustrators/translators) ---
        authors = books["main_author"].fillna("unknown").values
        self.author_names, a_idx = np.unique(authors, return_inverse=True)
        A = sp.csr_matrix((np.ones(n), (np.arange(n), a_idx)), shape=(n, len(self.author_names)))
        self.X = normalize(sp.hstack([T, A * self.author_weight]).tocsr())
        self._T = T
        self._top_neighbors()
        return self

    def _top_neighbors(self, chunk: int = 1000) -> None:
        n, k = self.X.shape[0], self.n_neighbors
        self.nn_idx = np.zeros((n, k), dtype=np.int32)
        self.nn_sim = np.zeros((n, k), dtype=np.float32)
        XT = self.X.T.tocsc()
        for s in range(0, n, chunk):
            S = (self.X[s:s + chunk] @ XT).toarray()
            S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -1  # drop self
            top = np.argpartition(-S, k, axis=1)[:, :k]
            sims = np.take_along_axis(S, top, axis=1)
            order = np.argsort(-sims, axis=1)
            self.nn_idx[s:s + chunk] = np.take_along_axis(top, order, axis=1)
            self.nn_sim[s:s + chunk] = np.take_along_axis(sims, order, axis=1)

    def top_tags(self, i: int, n: int = 5) -> list[str]:
        row = self._T[i]
        order = np.argsort(-row.data)[:n]
        return [str(self.tag_names[j]) for j in row.indices[order]]

    # ---------- scoring ----------
    def profile(self, items, weights) -> np.ndarray | None:
        """User taste vector = weighted sum of book vectors (negatives allowed)."""
        items = np.asarray(items, dtype=int)
        weights = np.asarray(weights, dtype=float)
        if len(items) == 0 or not np.any(weights > 0):
            return None
        v = np.asarray(self.X[items].T @ weights).ravel()
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else None

    def score_profile(self, prof: np.ndarray) -> np.ndarray:
        return np.asarray(self.X @ prof).ravel()

    def similar(self, i: int, n: int = 10) -> tuple[np.ndarray, np.ndarray]:
        return self.nn_idx[i, :n], self.nn_sim[i, :n]

    def sim_to_items(self, cand: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Cosine similarity matrix candidates x items (small, for explanations)."""
        return (self.X[cand] @ self.X[items].T).toarray()

    # ---------- persistence ----------
    def save(self, path) -> None:
        np.savez_compressed(
            path, X_data=self.X.data, X_indices=self.X.indices, X_indptr=self.X.indptr,
            X_shape=self.X.shape, T_data=self._T.data, T_indices=self._T.indices,
            T_indptr=self._T.indptr, T_shape=self._T.shape, tag_names=self.tag_names,
            nn_idx=self.nn_idx, nn_sim=self.nn_sim, author_weight=self.author_weight,
        )

    @classmethod
    def load(cls, path) -> "ContentModel":
        z = np.load(path, allow_pickle=False)
        m = cls(author_weight=float(z["author_weight"]), n_neighbors=z["nn_idx"].shape[1])
        m.X = sp.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]), shape=tuple(z["X_shape"]))
        m._T = sp.csr_matrix((z["T_data"], z["T_indices"], z["T_indptr"]), shape=tuple(z["T_shape"]))
        m.tag_names, m.nn_idx, m.nn_sim = z["tag_names"], z["nn_idx"], z["nn_sim"]
        return m
