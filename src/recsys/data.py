"""Load and prepare the Goodbooks-10k dataset.

Index convention used everywhere in the project:
    user index  u = user_id - 1   (0 .. 53423)
    book index  i = book_id - 1   (0 .. 9999)
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"

BOOK_COLS = [
    "book_id", "goodreads_book_id", "authors", "original_publication_year",
    "title", "original_title", "language_code", "average_rating",
    "ratings_count", "image_url", "small_image_url",
]

# Goodreads "tags" are user shelves. Many describe the reader, not the book
# (to-read, owned, kindle, 2016-reads ...). Remove them before modelling.
_SHELF_PATTERN = re.compile(
    r"(^|-)(to-?read|currently|read|reads|reading|re-?reads?|re-?reading|owned?|i-own|my|books?|kindle|"
    r"e-?books?|audio|audiobooks?|library|fav|favou?rites?|favs|wish|buy|"
    r"bought|tbr|default|have|dnf|did-not|finished|unfinished|abandoned|"
    r"book-?club|shelf|shelves|maybe|borrowed|gave-up|on-hold|series|"
    r"to-buy|want|need|wishlist|stars?|rated|reviewed|own-it|ya-books)($|-)"
)


def load_books() -> pd.DataFrame:
    books = pd.read_csv(RAW / "books.csv", usecols=BOOK_COLS)
    books = books.sort_values("book_id").reset_index(drop=True)
    books["idx"] = books["book_id"] - 1
    books["original_publication_year"] = (
        books["original_publication_year"].astype("Int64")
    )
    books["main_author"] = books["authors"].str.split(",").str[0].str.strip()
    return books


def load_ratings() -> pd.DataFrame:
    r = pd.read_csv(RAW / "ratings.csv", dtype={"user_id": np.int32, "book_id": np.int32, "rating": np.int8})
    r = r.drop_duplicates(["user_id", "book_id"], keep="last")
    r["u"] = r["user_id"] - 1
    r["i"] = r["book_id"] - 1
    return r.reset_index(drop=True)


def is_shelf_tag(name: str) -> bool:
    name = str(name).lower()
    if re.search(r"\d", name) or len(name) < 3:
        return True
    return bool(_SHELF_PATTERN.search(name))


def load_book_tags(min_books: int = 5) -> pd.DataFrame:
    """Return rows (i, tag_name, count) with shelf-like tags removed."""
    books = pd.read_csv(RAW / "books.csv", usecols=["book_id", "goodreads_book_id"])
    bt = pd.read_csv(RAW / "book_tags.csv")
    tags = pd.read_csv(RAW / "tags.csv")
    bt = bt.merge(tags, on="tag_id").merge(books, on="goodreads_book_id")
    bt = bt[~bt["tag_name"].map(is_shelf_tag)]
    bt = bt[bt["count"] > 0]
    bt = bt.groupby(["book_id", "tag_name"], as_index=False)["count"].sum()
    df = bt.groupby("tag_name")["book_id"].transform("size")
    bt = bt[df >= min_books]
    bt["i"] = bt["book_id"] - 1
    return bt[["i", "tag_name", "count"]].reset_index(drop=True)


def split_per_user(ratings: pd.DataFrame, test_frac: float = 0.2, seed: int = 42):
    """Random hold-out of test_frac of every user's ratings."""
    rng = np.random.default_rng(seed)
    rand = rng.random(len(ratings))
    # rank of the random number inside each user -> fraction position
    pos = pd.Series(rand).groupby(ratings["u"].values).rank(pct=True).values
    test_mask = pos <= test_frac
    return ratings[~test_mask].reset_index(drop=True), ratings[test_mask].reset_index(drop=True)


def to_csr(df: pd.DataFrame, n_users: int, n_items: int, transpose: bool = False) -> sp.csr_matrix:
    rows, cols = (df["i"].values, df["u"].values) if transpose else (df["u"].values, df["i"].values)
    shape = (n_items, n_users) if transpose else (n_users, n_items)
    m = sp.csr_matrix((df["rating"].values.astype(np.float32), (rows, cols)), shape=shape)
    m.sort_indices()
    return m
