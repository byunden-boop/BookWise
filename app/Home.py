import streamlit as st

st.set_page_config(page_title="BookWise: Book Recommender", page_icon="📚", layout="wide")

from common import book_grid, detail_panel, get_metrics, get_recommender, init_state, session_signals, sidebar_activity  # noqa: E402

init_state()
rec = get_recommender()
sidebar_activity()

st.title("📚 BookWise")
st.markdown(
    "Book recommendations that learn from **your behaviour**: the books you rate, like, "
    "dislike and open. Built on the **Goodbooks-10k** dataset (10,000 books, 53,424 readers, "
    "~6 million ratings) with a **hybrid machine-learning model**."
)

m = get_metrics()
if m:
    c = st.columns(4)
    c[0].metric("Books", f"{m['dataset']['books']:,}")
    c[1].metric("Readers", f"{m['dataset']['users']:,}")
    c[2].metric("Ratings", f"{m['dataset']['ratings']:,}")
    hyb = next(r for r in m["ranking_known_users"] if r["model"] == "Hybrid")
    c[3].metric("Hybrid Precision@10", f"{hyb['Precision@10']:.3f}")

st.markdown("""
**How to use**
1. **Rate Books**: search and give stars to a few books you know.
2. **Explore**: browse by genre; 👁 view, 👍 like, 👎 dislike. Every click is a signal.
3. **Existing User**: pick a real reader from the dataset and compare history vs. recommendations.
4. **About the Model**: method and evaluation results.
""")

detail_panel(rec)
sig = session_signals()
if sig.empty:
    st.subheader("🔥 Popular right now")
    st.caption("No activity yet, so this is the cold-start list (popularity). Interact with books to personalise.")
else:
    st.subheader("✨ Recommended for you")
    st.caption("Updated from everything you did this session.")
book_grid(rec.recommend(sig, n=10), key="home")
