"""Train, evaluate and save all models.

    python train.py                 # evaluate on 80/20 split, then fit final model on all data
    python train.py --skip-final    # only evaluation
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).parent / "src"))
from recsys.cf import ALSModel  # noqa: E402
from recsys.content import ContentModel  # noqa: E402
from recsys.data import MODELS, load_book_tags, load_books, load_ratings, split_per_user, to_csr  # noqa: E402
from recsys.evaluate import ranking_metrics, rating_metrics  # noqa: E402
from recsys.hybrid import HybridRecommender  # noqa: E402
from recsys.itemknn import ItemKNN  # noqa: E402


def popularity_from(ratings, n_items):
    """log(number of ratings) + small bonus for high average rating."""
    cnt = np.bincount(ratings["i"].values, minlength=n_items)
    avg = np.bincount(ratings["i"].values, weights=ratings["rating"].values, minlength=n_items) / np.maximum(cnt, 1)
    return np.log1p(cnt) + 0.5 * avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--factors", type=int, default=40)
    ap.add_argument("--reg", type=float, default=0.1)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--eval-users", type=int, default=2000)
    ap.add_argument("--skip-final", action="store_true")
    args = ap.parse_args()
    MODELS.mkdir(exist_ok=True)

    t0 = time.time()
    print("Loading data ...")
    books, ratings, tags = load_books(), load_ratings(), load_book_tags()
    n_users, n_items = ratings["u"].max() + 1, len(books)
    print(f"  {len(books)} books, {n_users} users, {len(ratings):,} ratings, {tags.tag_name.nunique()} tags")

    print("Content model ...")
    content = ContentModel().fit(books, tags)

    # ---------------- evaluation on hold-out split ----------------
    train, test = split_per_user(ratings, test_frac=0.2)
    R_train = to_csr(train, n_users, n_items)
    print(f"ALS on train split ({len(train):,} train / {len(test):,} test) ...")
    u_te, i_te, y_te = test["u"].values, test["i"].values, test["rating"].values
    cf = ALSModel(args.factors, args.reg, args.iters).fit(
        R_train, eval_fn=lambda m: {"test_rmse": float(np.sqrt(np.mean((m.predict(u_te, i_te) - y_te) ** 2)))})

    print("Item-kNN on train split ...")
    knn = ItemKNN().fit(R_train)
    rec = HybridRecommender(cf, knn, content, books, popularity_from(train, n_items))
    rating_tbl = rating_metrics(cf, train, test)
    print("\nRating prediction:\n", rating_tbl.to_string(index=False))
    print(f"\nRanking, known users ({args.eval_users} sampled) ...")
    rank_known = ranking_metrics(rec, R_train, test, n_users=args.eval_users)
    print(rank_known.to_string(index=False))
    print("\nRanking, simulated NEW users with only 5 ratings ...")
    rank_new = ranking_metrics(rec, R_train, test, n_users=args.eval_users, new_user_ratings=5)
    print(rank_new.to_string(index=False))

    metrics = {
        "params": vars(args),
        "hybrid_weights": rec.weights,
        "dataset": {"books": int(n_items), "users": int(n_users), "ratings": int(len(ratings))},
        "rating": rating_tbl.to_dict(orient="records"),
        "ranking_known_users": rank_known.to_dict(orient="records"),
        "ranking_new_users_5_ratings": rank_new.to_dict(orient="records"),
        "als_history": cf.history,
    }
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---------------- final model on all data ----------------
    if not args.skip_final:
        print("\nFinal ALS on all ratings ...")
        R_all = to_csr(ratings, n_users, n_items)
        cf_final = ALSModel(args.factors, args.reg, args.iters).fit(R_all, verbose=False)
        cf_final.save(MODELS / "cf.npz")
        ItemKNN().fit(R_all).save(MODELS / "itemknn.npz")
        content.save(MODELS / "content.npz")
        sp.save_npz(MODELS / "ratings_csr.npz", R_all)
        meta = books.copy()
        meta["popularity"] = popularity_from(ratings, n_items)
        meta["n_ratings_ds"] = np.bincount(ratings["i"].values, minlength=n_items)
        tag_top = tags.sort_values("count", ascending=False).groupby("i")["tag_name"].apply(lambda s: ", ".join(s.head(6)))
        meta["tags"] = tag_top.reindex(meta["idx"]).fillna("").values
        meta.to_csv(MODELS / "books_meta.csv", index=False)
        print(f"Saved models to {MODELS}")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
