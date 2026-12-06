# BookWise: Hybrid Book Recommender (Streamlit + Machine Learning)

A Streamlit website that recommends books from user behaviour (star ratings, likes,
dislikes, views). It uses the **Goodbooks-10k** dataset and a **hybrid** model that
combines collaborative filtering, content-based filtering and matrix factorisation.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py      # ~100 MB into data/raw/
python train.py                      # ~2-3 min: trains, evaluates, saves models/
streamlit run app/Home.py   # open http://localhost:8501
```

## Project structure

```
scripts/download_data.py   downloads Goodbooks-10k CSVs
src/recsys/
  data.py                  loading, shelf-tag cleaning, per-user train/test split
  cf.py                    ALS matrix factorisation (+ fold-in for new users)
  itemknn.py               item-based collaborative filtering (top-200 cosine neighbours)
  content.py               TF-IDF tag + author vectors, cosine similarity
  behavior.py              website events -> model inputs (weights per action)
  hybrid.py                weighted hybrid + explanations ("Readers who liked X ...")
  evaluate.py              RMSE/MAE, Precision/Recall/NDCG@10, coverage
train.py                   end-to-end training + evaluation -> models/metrics.json
notebooks/01_eda.ipynb     exploratory data analysis
notebooks/02_model_eval.ipynb  hyper-parameter tuning, weight tuning, comparison
app/                       Streamlit multipage website
  Home.py                  home: personalised / popular list
  pages/1_Rate_Books.py    search + star ratings -> live recommendations
  pages/2_Existing_User.py pick a dataset user: taste profile, history, recommendations
  pages/3_Explore.py       browse by genre; view / like / dislike signals
  pages/4_About_Model.py   method + evaluation results
```

## Method

**Data.** 10,000 books, 53,424 users, 5,976,479 ratings (1-5). Goodreads tags are cleaned:
shelf tags such as *to-read*, *owned*, *kindle* and tags with years are removed.

**Models.**

| Signal | Technique | Role |
|---|---|---|
| Item-kNN CF | cosine similarity between book audiences (binary user × book matrix), top-200 neighbours | main ranking signal: "readers who liked X also liked Y" |
| Content-based | TF-IDF of log tag counts + author one-hot, cosine similarity | genre/theme/author similarity, cold start, coverage |
| ALS matrix factorisation | `r = μ + b_u + b_i + p_u·q_i`, 40 factors, λ = 0.1, 12 iterations | rating prediction (predicted ★), part of hybrid |
| Popularity | log(#ratings) + 0.5 · mean rating | prior; used alone for cold start |

**Hybrid score.** Each signal is z-scored over all books:
`score = 0.5·kNN + 0.3·content + 0.2·ALS + 0.1·popularity`.

**User behaviour.** Website actions become weighted inputs (`src/recsys/behavior.py`):

| Action | ALS fold-in (rating, weight) | kNN / content weight |
|---|---|---|
| rate r ★ | (r, 1.0) | r − 3 |
| like | (5, 0.8) | +2 |
| dislike | (1, 0.8) | −2 |
| view | (4, 0.15 per view, max 0.45) | +0.5 per view, max 1.5 |

New users are *folded in*: their ALS vector is a single ridge regression on the fixed
book factors, so recommendations update instantly without retraining.

## Results (80/20 random split per user)

Rating prediction:

| Model | RMSE | MAE |
|---|---|---|
| Global mean | 0.990 | 0.774 |
| Item mean | 0.953 | 0.763 |
| ALS matrix factorisation | **0.812** | **0.633** |

Top-10 ranking, 2,000 known users (relevant = held-out book rated ≥ 4):

| Model | Precision@10 | Recall@10 | NDCG@10 | Coverage |
|---|---|---|---|---|
| Popularity | 0.074 | 0.077 | 0.091 | 0.003 |
| ALS (rank by predicted rating) | 0.004 | 0.004 | 0.004 | 0.059 |
| Item-kNN CF | 0.207 | 0.214 | 0.250 | 0.170 |
| Content-based | 0.153 | 0.158 | 0.184 | 0.388 |
| **Hybrid** | **0.218** | **0.225** | **0.263** | 0.186 |

Simulated new users with only 5 ratings: hybrid P@10 ≈ 0.148 (item-kNN 0.149, content 0.089,
popularity 0.074). Exact numbers are in `models/metrics.json` after training.

ALS ranked by predicted rating scores low on top-10: it picks niche books a user *would* rate
highly but has never read, so they are not in the test set. That is why ALS predicts ratings
and item-kNN drives the ranking.

## Possible extensions
- Implicit-feedback ALS / BPR on the `to_read.csv` interactions.
- Persist user sessions (SQLite) and retrain periodically.
- Diversity re-ranking (MMR) to avoid many books from one series.
