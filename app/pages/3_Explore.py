import streamlit as st

st.set_page_config(page_title="Explore", page_icon="🔎", layout="wide")

from common import all_tags, book_grid, detail_panel, get_recommender, init_state, session_signals, sidebar_activity  # noqa: E402

init_state()
rec = get_recommender()
sidebar_activity()
books = rec.books

st.title("🔎 Explore and react")
st.caption("👁 opens details (weak signal), 👍 like (strong), 👎 dislike (negative). "
           "Your recommendations below update after every click.")

detail_panel(rec)

sig = session_signals()
st.subheader("✨ Because of your activity" if not sig.empty else "🔥 Popular picks")
book_grid(rec.recommend(sig, n=5), key="exrec")

st.divider()
c1, c2, c3 = st.columns([2, 2, 1])
tag = c1.selectbox("Genre / tag", ["(any)"] + all_tags(books))
q = c2.text_input("Search title / author")
sort = c3.selectbox("Sort", ["Most popular", "Highest rated", "Newest"])

df = books
if tag != "(any)":
    df = df[df["tags"].fillna("").str.contains(rf"(?:^|, ){tag}(?:,|$)", regex=True)]
if q:
    df = df[df["title"].str.contains(q, case=False, na=False) | df["authors"].str.contains(q, case=False, na=False)]
key = {"Most popular": "ratings_count", "Highest rated": "average_rating", "Newest": "original_publication_year"}[sort]
df = df.sort_values(key, ascending=False)

per_page = 20
pages = max(1, (len(df) - 1) // per_page + 1)
page = st.number_input(f"Page (of {pages}, {len(df)} books)", 1, pages, 1)
book_grid(df.iloc[(page - 1) * per_page: page * per_page], key="browse", show_reason=False)
