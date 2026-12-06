import streamlit as st

st.set_page_config(page_title="Rate Books", page_icon="⭐", layout="wide")

from common import book_grid, detail_panel, get_recommender, init_state, session_signals, sidebar_activity  # noqa: E402

init_state()
rec = get_recommender()
sidebar_activity()
books = rec.books

st.title("⭐ Rate books you know")
st.caption("Each star rating is folded into the ALS model instantly (no retraining) and "
           "added to your content and item-kNN profiles.")

left, right = st.columns([3, 2], gap="large")
with left:
    q = st.text_input("Search by title or author", placeholder="e.g. Harry Potter, Tolkien, Dune")
    if q:
        mask = books["title"].str.contains(q, case=False, na=False) | books["authors"].str.contains(q, case=False, na=False)
        res = books[mask].sort_values("ratings_count", ascending=False).head(15)
        st.caption(f"{mask.sum()} matches, showing top {len(res)}")
    else:
        st.caption("Popular books to get started:")
        res = books.sort_values("ratings_count", ascending=False).head(15)
    book_grid(res, key="rate", cols=3, rate=True, actions=False, show_reason=False)

with right:
    sig = session_signals()
    n_rated = sum(e["type"] == "rate" for e in st.session_state["events"])
    st.subheader("Your recommendations")
    if sig.empty:
        st.info("Rate a few books on the left. 5 or more ratings give good results.")
    else:
        st.caption(f"Based on {n_rated} rating events plus your likes/views.")
        recs = rec.recommend(sig, n=10)
        book_grid(recs, key="raterec", cols=2)

detail_panel(rec)
