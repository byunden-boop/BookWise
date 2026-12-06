"""Collaborative filtering: explicit matrix factorization trained with ALS.

Model:   r_hat(u, i) = mu + b_u + b_i + p_u . q_i

Alternating Least Squares (ALS-WR, Zhou et al. 2008):
  * fix item side, solve a small ridge regression for every user
  * fix user side, solve a small ridge regression for every item
  * repeat.
The bias is learned together with the factors by appending a constant 1
column to the fixed side ("augmented" vectors).

Because every user is just one ridge regression on the item factors, a brand
new user (someone rating books in the web app) can be "folded in" instantly
without retraining the model.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


def _solve_side(R: sp.csr_matrix, other: np.ndarray, other_bias: np.ndarray,
                mu: float, reg: float) -> tuple[np.ndarray, np.ndarray]:
    """Solve factors + bias for every row of R given the other side fixed."""
    n_rows, k = R.shape[0], other.shape[1]
    X = np.hstack([other, np.ones((other.shape[0], 1))])  # augmented design
    out = np.zeros((n_rows, k + 1))
    eye = np.eye(k + 1)
    indptr, indices, data = R.indptr, R.indices, R.data
    for row in range(n_rows):
        s, e = indptr[row], indptr[row + 1]
        if s == e:
            continue
        cols = indices[s:e]
        Xr = X[cols]
        y = data[s:e] - mu - other_bias[cols]
        A = Xr.T @ Xr + reg * (e - s) * eye
        out[row] = np.linalg.solve(A, Xr.T @ y)
    return out[:, :k], out[:, k]


@dataclass
class ALSModel:
    n_factors: int = 40
    reg: float = 0.1
    n_iters: int = 12
    seed: int = 0

    def fit(self, R_ui: sp.csr_matrix, eval_fn=None, verbose: bool = True) -> "ALSModel":
        """R_ui: users x items CSR matrix of explicit ratings."""
        rng = np.random.default_rng(self.seed)
        n_users, n_items = R_ui.shape
        R_iu = R_ui.T.tocsr()
        self.mu = float(R_ui.data.mean())
        self.Q = rng.normal(0, 0.1, (n_items, self.n_factors))
        self.bi = np.zeros(n_items)
        self.P = np.zeros((n_users, self.n_factors))
        self.bu = np.zeros(n_users)
        self.history = []
        for it in range(1, self.n_iters + 1):
            t0 = time.time()
            self.P, self.bu = _solve_side(R_ui, self.Q, self.bi, self.mu, self.reg)
            self.Q, self.bi = _solve_side(R_iu, self.P, self.bu, self.mu, self.reg)
            row = {"iter": it, "train_rmse": self.rmse_sparse(R_ui), "sec": time.time() - t0}
            if eval_fn is not None:
                row.update(eval_fn(self))
            self.history.append(row)
            if verbose:
                print("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        return self

    # ---------- prediction ----------
    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        p = self.mu + self.bu[u] + self.bi[i] + np.einsum("ij,ij->i", self.P[u], self.Q[i])
        return np.clip(p, 1, 5)

    def rmse_sparse(self, R: sp.csr_matrix) -> float:
        coo = R.tocoo()
        pred = self.predict(coo.row, coo.col)
        return float(np.sqrt(np.mean((pred - coo.data) ** 2)))

    def score_user(self, u: int) -> np.ndarray:
        """Predicted rating for every item for a known user."""
        return self.mu + self.bu[u] + self.bi + self.Q @ self.P[u]

    # ---------- new users ----------
    def fold_in(self, items: np.ndarray, ratings: np.ndarray,
                weights: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """Compute (p_u, b_u) for an unseen user from a few (weighted) ratings."""
        items = np.asarray(items, dtype=int)
        ratings = np.asarray(ratings, dtype=float)
        w = np.ones(len(items)) if weights is None else np.asarray(weights, dtype=float)
        k = self.Q.shape[1]
        if len(items) == 0:
            return np.zeros(k), 0.0
        X = np.hstack([self.Q[items], np.ones((len(items), 1))])
        y = ratings - self.mu - self.bi[items]
        Xw = X * w[:, None]
        A = X.T @ Xw + self.reg * max(w.sum(), 1.0) * np.eye(k + 1)
        sol = np.linalg.solve(A, Xw.T @ y)
        return sol[:k], float(sol[k])

    def score_vector(self, p: np.ndarray, b: float) -> np.ndarray:
        return self.mu + b + self.bi + self.Q @ p

    # ---------- persistence ----------
    def save(self, path) -> None:
        np.savez_compressed(path, mu=self.mu, P=self.P.astype(np.float32), bu=self.bu.astype(np.float32),
                            Q=self.Q.astype(np.float32), bi=self.bi.astype(np.float32),
                            n_factors=self.n_factors, reg=self.reg)

    @classmethod
    def load(cls, path) -> "ALSModel":
        z = np.load(path)
        m = cls(n_factors=int(z["n_factors"]), reg=float(z["reg"]))
        m.mu, m.P, m.bu, m.Q, m.bi = float(z["mu"]), z["P"], z["bu"], z["Q"], z["bi"]
        return m
