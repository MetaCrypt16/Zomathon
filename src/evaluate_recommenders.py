"""Compare the recommenders on one chronological partial-cart benchmark."""

import argparse
import json
from pathlib import Path

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from xgboost import XGBClassifier


FEATURES = [
    "tifu_score", "global_popularity", "vendor_popularity",
    "user_history_orders", "days_since_last_order", "cart_size",
    "hour", "day_of_week", "cart_history_affinity",
]


def load_orders(path, identifiers=None):
    columns = ["order_id", "customer_id", "vendor_id", "product_id", "order_day", "order_time",
               "day_of_week"]
    lines = pd.read_csv(
        path, usecols=columns,
        dtype={name: "category" for name in columns if name not in ("order_id", "day_of_week")},
    ).dropna(subset=columns)
    days = lines.pop("order_day").str.extract(r"^\s*(\d+)\s+days?\s*$", expand=False)
    times = lines["order_time"].str.extract(r"^([01]\d|2[0-3]):[0-5]\d:[0-5]\d$", expand=False)
    valid = days.notna() & times.notna()
    print(f"Excluding {(~valid).sum():,} lines with invalid timestamps", flush=True)
    lines = lines.loc[valid].copy()
    lines["day"] = days.loc[valid].astype("int16")
    lines["hour"] = times.loc[valid].astype("int8")
    for name in ("customer_id", "vendor_id", "product_id"):
        if identifiers is not None:
            identifiers[name] = lines[name].cat.categories.to_numpy()
        lines[name] = lines[name].cat.codes
    return lines.sort_values(["day", "order_time", "order_id"], kind="stable").drop(columns="order_time")


class History:
    def __init__(self, lines):
        orders = lines.drop_duplicates("order_id")
        users = orders.groupby("customer_id", sort=False)
        self.counts = users.size().to_dict()
        self.last_day = users["day"].max().to_dict()
        orders_ago = users.cumcount(ascending=False)
        weights = pd.Series(np.power(0.9, orders_ago.to_numpy()), index=orders["order_id"])
        product = lines["product_id"].to_numpy()
        self.pif = csr_matrix(
            (lines["order_id"].map(weights).to_numpy(dtype=np.float32),
             (lines["customer_id"], product))
        )
        self.cosine_profiles = normalize(self.pif, norm="l2")
        self.transposed_profiles = self.cosine_profiles.T.tocsr()
        self.frequency_profiles = normalize(self.pif, norm="l1")
        self.vendor_counts = csr_matrix(
            (np.ones(len(lines), dtype=np.int32), (lines["vendor_id"], product)),
            shape=(int(lines["vendor_id"].max()) + 1, self.pif.shape[1]),
        )
        self.global_counts = np.bincount(product, minlength=self.pif.shape[1])

    def build_cart_affinity(self, lines):
        order = pd.factorize(lines["order_id"])[0]
        product = lines["product_id"].to_numpy()
        baskets = csr_matrix(
            (np.ones(len(lines), dtype=np.float32), (order, product)),
            shape=(int(order.max()) + 1, self.pif.shape[1]),
        )
        baskets.data.fill(1)
        counts = (baskets.T @ baskets).tocsr()
        support = counts.diagonal()
        # Shrink conditional frequencies for rare cart items.
        self.cart_affinity = counts.multiply((1 / (support + 10))[:, None]).tocsr()

    def rank(self, customer, vendor, cart, day, hour, weekday, *, cart_aware=False,
             menu=None):
        if menu is None and 0 <= vendor < self.vendor_counts.shape[0]:
            candidates = self.vendor_counts.getrow(vendor).indices
        else:
            candidates = np.asarray([] if menu is None else menu, dtype=int)
        candidates = candidates[~np.isin(candidates, cart)]
        if not len(candidates):
            return candidates, np.empty((0, len(FEATURES) + 2 * cart_aware)), np.empty(0)

        known = candidates < self.pif.shape[1]
        known_items = candidates[known]
        popularity = np.zeros(len(candidates))
        global_pop = np.zeros(len(candidates))
        if 0 <= vendor < self.vendor_counts.shape[0]:
            popularity[known] = self.vendor_counts.getrow(vendor)[:, known_items].toarray().ravel()
        global_pop[known] = self.global_counts[known_items]
        scores = np.zeros(len(candidates), dtype=np.float32)
        affinity = 0.0
        if customer in self.counts:
            profile = self.frequency_profiles.getrow(customer)
            affinity = float(profile[:, cart[cart < self.pif.shape[1]]].sum())
            similarities = self.cosine_profiles.getrow(customer) @ self.transposed_profiles
            other = similarities.indices != customer
            neighbors, weights = similarities.indices[other], similarities.data[other]
            nearest = np.lexsort((neighbors, -weights))[:300]
            neighbor_profiles = self.pif[neighbors[nearest]]
            neighbor_weights = weights[nearest]
            scores[known] = 0.7 * profile[:, known_items].toarray().ravel()
            total = float(neighbor_weights @ np.asarray(neighbor_profiles.sum(axis=1)).ravel())
            if total > 0:
                scores[known] += 0.3 * np.asarray(
                    neighbor_profiles[:, known_items].T @ neighbor_weights
                ).ravel() / total

        combined = scores
        if cart_aware:
            affinity_scores = np.zeros(len(candidates))
            known_cart = cart[(cart >= 0) & (cart < self.pif.shape[1])]
            if len(known_cart):
                affinities = self.cart_affinity[known_cart][:, known_items].toarray()
                affinity_scores[known] = affinities.max(axis=0)
            combined = scores + affinity_scores

        # Vendor popularity breaks ties; global popularity supports new restaurants.
        fallback = -global_pop if cart_aware else candidates
        top = np.lexsort((candidates, fallback, -popularity, -combined))[:50]
        features = [
            scores[top], np.log1p(global_pop[top]), np.log1p(popularity[top]),
            np.full(len(top), self.counts.get(customer, 0)),
            np.full(len(top), day - self.last_day.get(customer, day)),
            np.full(len(top), len(cart)), np.full(len(top), hour),
            np.full(len(top), weekday), np.full(len(top), affinity),
        ]
        if cart_aware:
            features.extend([affinity_scores[top], combined[top]])
        return candidates[top], np.column_stack(features).astype(np.float32), combined[top]

    def query_features(self, orders, rng, *, cart_aware=False):
        features, labels, target_counts = [], [], []
        for row in orders.itertuples(index=False):
            items = rng.permutation(np.unique(row.product_id))
            cart_size = int(rng.integers(1, len(items)))
            cart, targets = items[:cart_size], items[cart_size:]
            candidates, data, _ = self.rank(
                row.customer_id, row.vendor_id, cart, row.day, row.hour, row.day_of_week,
                cart_aware=cart_aware,
            )
            target_counts.append(len(targets))
            features.append(data)
            labels.append(np.isin(candidates, targets))
        return features, labels, np.asarray(target_counts)


def sample_orders(lines, limit, rng):
    eligible = lines.groupby("order_id", sort=False)["product_id"].nunique()
    order_ids = rng.choice(eligible.index[eligible >= 2], min(limit, (eligible >= 2).sum()),
                           replace=False)
    sampled = lines.loc[lines["order_id"].isin(order_ids)]
    return sampled.groupby("order_id", sort=False).agg(
        customer_id=("customer_id", "first"), vendor_id=("vendor_id", "first"),
        day=("day", "first"), hour=("hour", "first"), day_of_week=("day_of_week", "first"),
        product_id=("product_id", list),
    )


def measure(labels, target_counts, scores=None):
    offsets = np.cumsum([len(items) for items in labels])
    ranked = labels if scores is None else [
        items[np.argsort(-query_scores, kind="stable")]
        for items, query_scores in zip(labels, np.split(scores, offsets[:-1]), strict=True)
    ]
    discounts = 1 / np.log2(np.arange(2, 12))
    ideal_gain = np.cumsum(discounts)[np.minimum(target_counts, 10) - 1]
    recall = np.array([items[:10].sum() for items in ranked]) / target_counts
    ndcg = np.array([items[:10] @ discounts[:min(len(items), 10)] for items in ranked]) / ideal_gain
    return recall, ndcg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=Path, default=Path("data/orders_sg.txt"))
    parser.add_argument("--output", type=Path, default=Path("reports/evaluation_results.json"))
    parser.add_argument("--train-carts", type=int, default=8000)
    parser.add_argument("--test-carts", type=int, default=5000)
    args = parser.parse_args()
    seed = 42
    rng = np.random.default_rng(seed)
    print("Loading and sorting orders", flush=True)
    lines = load_orders(args.orders)
    order_days = lines.drop_duplicates("order_id")["day"]
    fit_day, test_day = (int(day) for day in order_days.quantile([0.65, 0.82]))
    if not order_days.min() < fit_day < test_day <= order_days.max():
        raise ValueError("The dataset needs three distinct chronological windows.")
    print(f"Building history through day {fit_day - 1}", flush=True)
    history_lines = lines.loc[lines["day"] < fit_day]
    history = History(history_lines)
    window_sizes = {
        "history": int(history_lines["order_id"].nunique()),
        "fit": int(((order_days >= fit_day) & (order_days < test_day)).sum()),
        "test": int((order_days >= test_day).sum()),
    }
    training = sample_orders(lines.loc[lines["day"].between(fit_day, test_day - 1)], args.train_carts, rng)
    test = sample_orders(lines.loc[lines["day"] >= test_day], args.test_carts, rng)
    print(f"Generating candidates for {len(training):,} training and {len(test):,} test carts", flush=True)
    train_features, train_labels, _ = history.query_features(training, rng)
    test_features, test_labels, counts = history.query_features(test, rng)
    train_x, train_y = np.vstack(train_features), np.concatenate(train_labels)
    test_x = np.vstack(test_features)
    models = {
        "TIFU-KNN": None,
        "TIFU-KNN + XGBoost": XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=4,
        ),
        "TIFU-KNN + LightGBM": LGBMClassifier(
            n_estimators=100, learning_rate=0.1, random_state=seed, n_jobs=4, verbosity=-1,
        ),
    }
    metrics = {}
    for name, model in models.items():
        print(f"Evaluating {name}", flush=True)
        scores = None
        if model is not None:
            model.fit(train_x, train_y)
            scores = model.predict_proba(test_x)[:, 1]
        recall, ndcg = measure(test_labels, counts, scores)
        metrics[name] = {"recall_at_10": float(recall.mean()), "ndcg_at_10": float(ndcg.mean())}

    results = {
        "seed": seed, "fit_start_day": fit_day, "test_start_day": test_day,
        "orders_by_window": window_sizes, "source": args.orders.name,
        "train_carts": len(training), "test_carts": len(test),
        "train_candidate_rows": len(train_y), "test_candidate_rows": len(test_x),
        "test_carts_without_candidates": sum(len(items) == 0 for items in test_labels),
        "candidate_recall": float(np.mean([items.sum() / count for items, count in zip(test_labels, counts)])),
        "features": FEATURES, "metrics": metrics,
    }
    summary = json.dumps(results, indent=2)
    args.output.write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
