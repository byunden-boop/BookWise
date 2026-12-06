"""Turn website behaviour (views, likes, dislikes, star ratings) into model input.

Implicit signals are weaker evidence than an explicit rating, so they get
smaller weights. The same events feed both models:

event            CF fold-in (rating, weight)      content profile weight
-------------    ---------------------------      ----------------------
rate r (1..5)    (r, 1.0)                         r - 3   (1-2 stars = negative)
like             (5, 0.8)                         +2
dislike          (1, 0.8)                         -2
view (n times)   (4, 0.15 per view, max 0.45)     +0.5 per view, max 1.5
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Signals:
    cf_items: np.ndarray
    cf_ratings: np.ndarray
    cf_weights: np.ndarray
    ct_items: np.ndarray
    ct_weights: np.ndarray
    exclude: set = field(default_factory=set)

    @property
    def strength(self) -> float:
        """Number of 'rating-equivalents' the user gave us; drives the hybrid mix."""
        return float(self.cf_weights.sum())

    @property
    def empty(self) -> bool:
        return len(self.cf_items) == 0


def events_to_signals(events: list[dict]) -> Signals:
    """events: [{"type": "view"|"like"|"dislike"|"rate", "i": book_index, "rating": int?}, ...]"""
    views = defaultdict(int)
    final = {}  # last explicit action per book wins
    for ev in events:
        i = int(ev["i"])
        if ev["type"] == "view":
            views[i] += 1
        elif ev["type"] in ("like", "dislike"):
            final[i] = (ev["type"], None)
        elif ev["type"] == "rate":
            final[i] = ("rate", int(ev["rating"]))
        elif ev["type"] == "unrate":
            final.pop(i, None)

    cf_i, cf_r, cf_w, ct_i, ct_w = [], [], [], [], []
    for i, (kind, r) in final.items():
        if kind == "rate":
            cf_i.append(i); cf_r.append(r); cf_w.append(1.0)
            ct_i.append(i); ct_w.append(r - 3.0)
        elif kind == "like":
            cf_i.append(i); cf_r.append(5); cf_w.append(0.8)
            ct_i.append(i); ct_w.append(2.0)
        else:  # dislike
            cf_i.append(i); cf_r.append(1); cf_w.append(0.8)
            ct_i.append(i); ct_w.append(-2.0)
    for i, n in views.items():
        if i in final:
            continue
        cf_i.append(i); cf_r.append(4); cf_w.append(min(0.15 * n, 0.45))
        ct_i.append(i); ct_w.append(min(0.5 * n, 1.5))

    return Signals(np.array(cf_i, dtype=int), np.array(cf_r, dtype=float), np.array(cf_w, dtype=float),
                   np.array(ct_i, dtype=int), np.array(ct_w, dtype=float),
                   exclude=set(final) | set(views))


def ratings_to_signals(items, ratings) -> Signals:
    """Signals for a dataset user who only has explicit ratings."""
    items = np.asarray(items, dtype=int)
    ratings = np.asarray(ratings, dtype=float)
    return Signals(items, ratings, np.ones(len(items)), items, ratings - 3.0, exclude=set(items.tolist()))
