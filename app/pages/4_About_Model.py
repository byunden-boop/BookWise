import pandas as pd
import streamlit as st

st.set_page_config(page_title="About the Model", page_icon="🧠", layout="wide")

from common import get_metrics, get_recommender, sidebar_activity  # noqa: E402

rec = get_recommender()
sidebar_activity()
m = get_metrics()

st.title("🧠 How the recommender works")
w = rec.weights
st.markdown(f"""
### Data
**Goodbooks-10k**: 10,000 popular Goodreads books, 53,424 users, ~6M explicit ratings (1-5 ★),
plus user-assigned tags. Shelf-like tags (*to-read*, *owned*, *kindle*, ...) are removed because
they describe the reader, not the book.

### Four signals
| Signal | Model | Idea |
|---|---|---|
| **Item-kNN CF** | cosine similarity of book audiences, top-200 neighbours | readers who liked X also liked Y |
| **Content** | TF-IDF over tags + author, cosine similarity | same genres / themes / author |
| **ALS** | matrix factorisation `r = μ + b_u + b_i + p_u·q_i`, 40 factors | predicted star rating |
| **Popularity** | log(#ratings) + 0.5 · mean rating | prior for cold start |

### Hybrid score
Each signal is z-scored over all books and combined:

`score = {w['knn']} · kNN + {w['content']} · content + {w['als']} · ALS + {w['pop']} · popularity`

### User behaviour → model input
| Action | ALS fold-in (rating, weight) | kNN / content weight |
|---|---|---|
| rate r ★ | (r, 1.0) | r − 3 |
| 👍 like | (5, 0.8) | +2 |
| 👎 dislike | (1, 0.8) | −2 |
| 👁 view | (4, 0.15 per view) | +0.5 per view |

New visitors are **folded in**: their ALS vector is one ridge regression on the fixed book
factors, so recommendations update instantly without retraining.
""")

if not m:
    st.warning("models/metrics.json missing. Run train.py.")
    st.stop()

st.header("Evaluation (80/20 random split per user)")
c1, c2 = st.columns(2)
with c1:
    st.subheader("Rating prediction")
    st.dataframe(pd.DataFrame(m["rating"]).style.format({"RMSE": "{:.4f}", "MAE": "{:.4f}"}),
                 hide_index=True, width="stretch")
with c2:
    st.subheader("ALS training curve")
    h = pd.DataFrame(m["als_history"]).set_index("iter")[["train_rmse", "test_rmse"]]
    st.line_chart(h, height=230)

fmt = {c: "{:.4f}" for c in ["Precision@10", "Recall@10", "NDCG@10", "Coverage"]}
st.subheader("Top-10 ranking: known users")
st.caption("Relevant = held-out book the user rated ≥ 4. 2,000 sampled users.")
k = pd.DataFrame(m["ranking_known_users"])
st.dataframe(k.style.format(fmt).highlight_max(subset=list(fmt), color="#c8e6c9"), hide_index=True, width="stretch")
st.bar_chart(k.set_index("model")[["Precision@10", "NDCG@10"]], stack=False, height=280)

st.subheader("Top-10 ranking: simulated new users (only 5 ratings, folded in)")
n = pd.DataFrame(m["ranking_new_users_5_ratings"])
st.dataframe(n.style.format(fmt).highlight_max(subset=list(fmt), color="#c8e6c9"), hide_index=True, width="stretch")

st.info("Why does *ALS ranked by predicted rating* score so low on top-10? It finds niche books a user "
        "*would* rate highly, but the user usually never read them, so they are not in the test set. "
        "This is why ALS is used for rating prediction and as one part of the hybrid, while item-kNN "
        "drives ranking.")
