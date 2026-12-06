import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Existing User", page_icon="👤", layout="wide")

from common import book_grid, detail_panel, get_ratings, get_recommender, init_state, ratings_to_signals, sidebar_activity  # noqa: E402

init_state()
rec = get_recommender()
R = get_ratings()
sidebar_activity()
books = rec.books

st.title("👤 Recommendations for an existing reader")
st.caption("Pick any of the 53,424 users in Goodbooks-10k. Their trained ALS user vector, their rated "
           "books (item-kNN + content profile) and the popularity prior make the hybrid recommendation.")

c1, c2 = st.columns([1, 3])
if "uid" not in st.session_state:
    st.session_state["uid"] = 314
if c1.button("🎲 Random user"):
    st.session_state["uid"] = int(np.random.randint(1, R.shape[0] + 1))
uid = c1.number_input("User ID", 1, R.shape[0], key="uid")
u = uid - 1

s, e = R.indptr[u], R.indptr[u + 1]
items, ratings = R.indices[s:e], R.data[s:e]
hist = books.iloc[items].copy()
hist["user_rating"] = ratings.astype(int)

with c2:
    m = st.columns(4)
    m[0].metric("Books rated", len(items))
    m[1].metric("Average stars given", f"{ratings.mean():.2f}")
    m[2].metric("5-star books", int((ratings == 5).sum()))
    m[3].metric("ALS user bias", f"{rec.als.bu[u]:+.2f}")

tags = hist[hist.user_rating >= 4]["tags"].fillna("").str.split(", ").explode()
tags = tags[tags != ""].value_counts().head(12)
if len(tags):
    st.markdown("**Taste profile** (most frequent tags in books this user rated 4-5 ★)")
    st.bar_chart(tags, horizontal=True, height=260)

t1, t2, t3 = st.tabs(["✨ Recommendations", "❤️ Top rated history", "👎 Lowest rated"])
with t1:
    recs = rec.recommend(ratings_to_signals(items, ratings), n=15, user_index=u)
    book_grid(recs, key="urec")
with t2:
    top = hist.sort_values(["user_rating", "ratings_count"], ascending=False).head(15)
    top["reason"] = "User rated " + top["user_rating"].map(lambda r: "★" * r)
    book_grid(top, key="uhist", actions=False)
with t3:
    low = hist.sort_values(["user_rating", "ratings_count"], ascending=[True, False]).head(10)
    low["reason"] = "User rated " + low["user_rating"].map(lambda r: "★" * r)
    book_grid(low, key="ulow", actions=False)

with st.expander("All rated books (table)"):
    st.dataframe(hist[["title", "main_author", "user_rating", "average_rating", "tags"]]
                 .sort_values("user_rating", ascending=False), hide_index=True, width="stretch")
detail_panel(rec)
