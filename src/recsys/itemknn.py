"""Item-based collaborative filtering ("readers who liked X also liked Y").

similarity(i, j) = cosine between the columns of the binary user x book matrix,
i.e. how much the *audiences* of two books overlap. Only the top-K neighbours
of each book are kept (sparse), so the model stays small (10k x 200).

score(candidate) = sum over books the user interacted with:
                   similarity(book, candidate) * weight(book)
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize


class ItemKNN:
    def __init__(self, k: int = 200):
        self.k = k

    def fit(self, R_ui: sp.csr_matrix, chunk: int = 2000) -> "ItemKNN":
        B = R_ui.copy()
        B.data[:] = 1.0
        Bn = normalize(B.T.tocsr())  # items x users, unit rows
        BnT = Bn.T.tocsc()
        n, k = Bn.shape[0], self.k
        idx = np.zeros((n, k), dtype=np.int32)
        val = np.zeros((n, k), dtype=np.float32)
        for s in range(0, n, chunk):
            S = (Bn[s:s + chunk] @ BnT).toarray()
            S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = 0
            top = np.argpartition(-S, k, axis=1)[:, :k]
            v = np.take_along_axis(S, top, axis=1)
            order = np.argsort(-v, axis=1)
            idx[s:s + chunk] = np.take_along_axis(top, order, axis=1)
            val[s:s + chunk] = np.take_along_axis(v, order, axis=1)
        self.nn_idx, self.nn_sim = idx, val
        self.S = sp.csr_matrix((val.ravel(), idx.ravel(), np.arange(0, n * k + 1, k)), shape=(n, n))
        return self

    def score(self, items, weights) -> np.ndarray:
        items = np.asarray(items, dtype=int)
        weights = np.asarray(weights, dtype=float)
        if len(items) == 0:
            return np.zeros(self.S.shape[0])
        return np.asarray(self.S[items].T @ weights).ravel()

    def contributions(self, cand: np.ndarray, items: np.ndarray) -> np.ndarray:
        """sim(item, candidate) matrix, candidates x items (for explanations)."""
        return self.S[items][:, cand].toarray().T

    def also_liked(self, i: int, n: int = 10):
        return self.nn_idx[i, :n], self.nn_sim[i, :n]

    def save(self, path) -> None:
        np.savez_compressed(path, nn_idx=self.nn_idx, nn_sim=self.nn_sim)

    @classmethod
    def load(cls, path) -> "ItemKNN":
        z = np.load(path)
        m = cls(k=z["nn_idx"].shape[1])
        m.nn_idx, m.nn_sim = z["nn_idx"], z["nn_sim"]
        n, k = m.nn_idx.shape
        m.S = sp.csr_matrix((m.nn_sim.ravel(), m.nn_idx.ravel(), np.arange(0, n * k + 1, k)), shape=(n, n))
        return m
