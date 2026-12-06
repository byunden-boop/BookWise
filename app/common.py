"""Shared helpers for all Streamlit pages: model loading, session behaviour, book cards."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.behavior import Signals, events_to_signals, ratings_to_signals  # noqa: E402,F401
from recsys.cf import ALSModel  # noqa: E402
from recsys.content import ContentModel  # noqa: E402
from recsys.hybrid import HybridRecommender  # noqa: E402
from recsys.itemknn import ItemKNN  # noqa: E402

MODELS = ROOT / "models"
PLACEHOLDER = "https://s.gr-assets.com/assets/nophoto/book/111x148-bcc042a9c91a29c1d680899eff700a03.png"


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading models ...")
def get_recommender() -> HybridRecommender:
    if not (MODELS / "cf.npz").exists():
        st.error("Models not found. Run `python scripts/download_data.py` and `python train.py` first.")
        st.stop()
    books = pd.read_csv(MODELS / "books_meta.csv")
    books["title"] = books["title"].astype(str)
    books["year"] = books["original_publication_year"].astype("Int64")
    return HybridRecommender(
        ALSModel.load(MODELS / "cf.npz"), ItemKNN.load(MODELS / "itemknn.npz"),
        ContentModel.load(MODELS / "content.npz"), books, books["popularity"].values,
    )


@st.cache_resource(show_spinner="Loading ratings ...")
def get_ratings() -> sp.csr_matrix:
    return sp.load_npz(MODELS / "ratings_csr.npz").tocsr()


@st.cache_data
def get_metrics() -> dict | None:
    p = MODELS / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def all_tags(_books: pd.DataFrame, top: int = 60) -> list[str]:
    s = _books["tags"].fillna("").str.split(", ").explode()
    return s[s != ""].value_counts().head(top).index.tolist()


# ---------------------------------------------------------------- behaviour
def init_state() -> None:
    st.session_state.setdefault("events", [])


def log_event(kind: str, i: int, rating: int | None = None) -> None:
    init_state()
    ev = {"type": kind, "i": int(i)}
    if rating is not None:
        ev["rating"] = int(rating)
    st.session_state["events"].append(ev)


def session_signals() -> Signals:
    init_state()
    return events_to_signals(st.session_state["events"])


def current_rating(i: int) -> int | None:
    """Last star rating this session gave book i (None if not rated)."""
    for ev in reversed(st.session_state.get("events", [])):
        if ev["i"] == i and ev["type"] in ("rate", "unrate"):
            return ev.get("rating")
    return None


def sidebar_activity() -> None:
    init_state()
    evs = st.session_state["events"]
    counts = {k: sum(e["type"] == k for e in evs) for k in ("rate", "like", "dislike", "view")}
    with st.sidebar:
        st.subheader("Your session")
        c1, c2 = st.columns(2)
        c1.metric("Ratings", counts["rate"])
        c2.metric("Likes", counts["like"])
        c1.metric("Dislikes", counts["dislike"])
        c2.metric("Views", counts["view"])
        if evs and st.button("Reset session", width="stretch"):
            st.session_state["events"] = []
            st.rerun()


# ---------------------------------------------------------------- UI pieces
def _stars(x: float) -> str:
    return f"★ {x:.2f}" if pd.notna(x) else ""


def book_card(row: pd.Series, key: str, actions: bool = True, show_reason: bool = True,
              rate: bool = False) -> None:
    with st.container(border=True):
        url = row.get("image_url")
        if not isinstance(url, str) or "nophoto" in url:
            url = PLACEHOLDER
        st.image(url, width=110)
        st.markdown(f"**{row['title'][:70]}**")
        meta = f"{row['main_author']}"
        if pd.notna(row.get("year")):
            meta += f" · {row['year']}"
        st.caption(f"{meta}  \n{_stars(row['average_rating'])} avg")
        if show_reason and isinstance(row.get("reason"), str):
            st.caption(f"💡 {row['reason']}")
        if rate:
            i = int(row["idx"])
            k = f"{key}_stars_{i}"
            prev = current_rating(i)
            if k not in st.session_state and prev is not None:
                st.session_state[k] = prev - 1
            st.feedback("stars", key=k, on_change=_on_rate, args=(k, i))
        if actions:
            i = int(row["idx"])
            c1, c2, c3 = st.columns(3)
            c1.button("👁", key=f"{key}_v_{i}", help="View details", on_click=_on_view, args=(i,))
            c2.button("👍", key=f"{key}_l_{i}", help="Like", on_click=_on_like, args=(i, "like"))
            c3.button("👎", key=f"{key}_d_{i}", help="Not for me", on_click=_on_like, args=(i, "dislike"))


# Callbacks run *before* the page re-renders, so recommendations update on the same click.
def _on_view(i: int) -> None:
    log_event("view", i)
    st.session_state["detail"] = i


def _on_like(i: int, kind: str) -> None:
    log_event(kind, i)
    st.toast("👍 Liked" if kind == "like" else "👎 Noted: fewer books like this")


def _on_rate(k: str, i: int) -> None:
    v = st.session_state.get(k)
    if v is None:
        log_event("unrate", i)
    else:
        log_event("rate", i, rating=v + 1)


def book_grid(df: pd.DataFrame, key: str, cols: int = 5, **kw) -> None:
    rows = list(df.iterrows())
    for s in range(0, len(rows), cols):
        columns = st.columns(cols)
        for c, (_, row) in zip(columns, rows[s:s + cols]):
            with c:
                book_card(row, key=key, **kw)


def detail_panel(rec: HybridRecommender) -> None:
    """Show details for the last viewed book (set by the 👁 button)."""
    i = st.session_state.get("detail")
    if i is None:
        return
    b = rec.books.iloc[i]
    with st.expander(f"📖 Details: {b['title']}", expanded=True):
        c1, c2 = st.columns([1, 4])
        c1.image(b["image_url"] if isinstance(b["image_url"], str) else PLACEHOLDER, width=140)
        with c2:
            st.markdown(f"### {b['title']}")
            st.write(f"**Author(s):** {b['authors']}")
            st.write(f"**Published:** {b['year'] if pd.notna(b['year']) else '?'} · "
                     f"**Average rating:** {b['average_rating']:.2f} "
                     f"({int(b['ratings_count']):,} Goodreads ratings)")
            st.write(f"**Tags:** {b['tags']}")
            if st.button("Close", key="close_detail"):
                st.session_state["detail"] = None
                st.rerun()
        t1, t2 = st.tabs(["Similar content", "Readers also liked"])
        with t1:
            st.caption("Content-based: nearest books by tags and author (cosine similarity).")
            book_grid(rec.similar_books(i, 5), key=f"sim{i}", show_reason=False)
        with t2:
            st.caption("Item-kNN collaborative filtering: books with the most overlapping readers.")
            book_grid(rec.also_liked(i, 5), key=f"also{i}", show_reason=False)
