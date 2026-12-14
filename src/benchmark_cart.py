"""Fit and compare cart-aware recommendations on later partial carts."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from evaluate_recommenders import History, load_orders, measure, sample_orders


def queries(history, orders, seed, cart_aware, restaurant_types):
    rng = np.random.default_rng(seed)
    labels, features, counts, segments = [], [], [], []
    for order in orders.itertuples(index=False):
        items = rng.permutation(np.unique(order.product_id))
        size = int(rng.integers(1, len(items)))
        cart, target = items[:size], items[size:]
        ranked, data, _ = history.rank(
            order.customer_id, order.vendor_id, cart, order.day, order.hour,
            order.day_of_week, cart_aware=cart_aware,
        )
        labels.append(np.isin(ranked, target))
        features.append(data)
        counts.append(len(target))
        segments.append((
            "cart=single" if size == 1 else "cart=multiple",
            "customer=returning" if order.customer_id in history.counts else "customer=new",
            "availability=has_candidates" if len(ranked) else "availability=no_candidates",
            f"restaurant={restaurant_types.get(order.vendor_id, 'unknown')}",
            f"hour={order.hour // 6 * 6:02d}-{order.hour // 6 * 6 + 5:02d}",
        ))
    return labels, np.vstack(features), np.asarray(counts), np.asarray(segments)


def summarize(data, scores=None):
    labels, _, target_counts, segments = data
    recall, ndcg = measure(labels, target_counts, scores)
    ranked = labels
    if scores is not None:
        offsets = np.cumsum([len(items) for items in labels])
        ranked = [
            items[np.argsort(-probabilities, kind="stable")]
            for items, probabilities in zip(labels, np.split(scores, offsets[:-1]), strict=True)
        ]
    precision = np.array([items[:10].sum() / 10 for items in ranked])
    hits = np.array([items[:10].any() for items in ranked])

    def metrics(indices):
        return {
            "queries": int(indices.sum()),
            "precision_at_10": float(precision[indices].mean()),
            "recall_at_10": float(recall[indices].mean()),
            "ndcg_at_10": float(ndcg[indices].mean()),
            "offline_hit_rate_at_10": float(hits[indices].mean()),
        }

    result = metrics(np.ones(len(labels), dtype=bool))
    result["candidate_recall"] = float(np.mean(
        [items.sum() / total for items, total in zip(labels, target_counts, strict=True)]
    ))
    result["carts_without_candidates"] = sum(not len(items) for items in labels)
    result["segments"] = {str(segment): metrics((segments == segment).any(axis=1))
                          for segment in np.unique(segments)}
    if scores is not None:
        result["candidate_roc_auc"] = float(roc_auc_score(np.concatenate(labels), scores))
    return result


def replay(history, orders):
    examples = []
    for order in orders.itertuples():
        items = np.unique(order.product_id)
        if len(items) < 3:
            continue
        stages = []
        for size in range(1, len(items)):
            cart = items[:size]
            ranked, _, _ = history.rank(
                order.customer_id, order.vendor_id, cart, order.day, order.hour,
                order.day_of_week, cart_aware=True,
            )
            assert not np.intersect1d(cart, ranked).size
            stages.append({"cart": cart.tolist(), "top_10": ranked[:10].tolist()})
        examples.append({"order_id": int(order.Index), "stages": stages})
        if len(examples) == 3:
            break
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=Path, default=Path("data/orders_sg.txt"))
    parser.add_argument("--vendors", type=Path, default=Path("data/vendors_sg.txt"))
    parser.add_argument("--output", type=Path, default=Path("reports/cart_benchmark_results.json"))
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--refresh-history", action="store_true",
                        help="Publish a serving snapshot using all available history after validation.")
    parser.add_argument("--train-carts", type=int, default=8000)
    parser.add_argument("--test-carts", type=int, default=5000)
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    identifiers = {}
    print("Loading chronological order data", flush=True)
    lines = load_orders(args.orders, identifiers)
    vendor_metadata = pd.read_csv(args.vendors, usecols=["vendor_id", "chain_id"], dtype=str)
    chains = vendor_metadata.drop_duplicates("vendor_id").set_index("vendor_id")["chain_id"]
    restaurant_types = {
        code: "chain" if pd.notna(chains[vendor]) and chains[vendor] != "Independent"
        else "independent"
        for code, vendor in enumerate(identifiers["vendor_id"]) if vendor in chains
    }
    days = lines.drop_duplicates("order_id")["day"]
    fit, test = map(int, days.quantile([0.65, 0.82]))
    if not days.min() < fit < test <= days.max():
        raise ValueError("Three distinct chronological windows are required.")
    historical = lines[lines["day"] < fit]
    print("Building purchase history and cart co-purchase scores", flush=True)
    history = History(historical)
    history.build_cart_affinity(historical)
    train_orders = sample_orders(lines[lines["day"].between(fit, test - 1)], args.train_carts, rng)
    test_orders = sample_orders(lines[lines["day"] >= test], args.test_carts, rng)
    print(f"Scoring {len(train_orders)} fit carts and {len(test_orders)} held-out carts", flush=True)
    baseline = queries(history, test_orders, 43, False, restaurant_types)
    cart_aware = queries(history, test_orders, 43, True, restaurant_types)
    labels, features, _, _ = queries(history, train_orders, 44, True, restaurant_types)
    reranker = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                             random_state=42, n_jobs=4)
    reranker.fit(features, np.concatenate(labels))
    results = {
        "fit_start_day": fit, "test_start_day": test, "fit_carts": len(train_orders),
        "test_carts": len(test_orders), "seed": 42,
        "metrics": {
            "tifu_knn": summarize(baseline),
            "cart_aware": summarize(cart_aware),
            "cart_aware_xgboost": summarize(cart_aware, reranker.predict_proba(cart_aware[1])[:, 1]),
        },
        "sequential_replay_examples": replay(history, test_orders),
    }
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if args.artifact:
        if args.refresh_history:
            print("Building serving features from the full refreshed order feed", flush=True)
            history = History(lines)
            history.build_cart_affinity(lines)
        args.artifact.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.artifact.parent) as directory:
            candidate = Path(directory) / "model.joblib"
            joblib.dump({
                "version": 1, "snapshot_id": datetime.now(timezone.utc).isoformat(),
                "test_start_day": test, "history": history, "identifiers": identifiers,
                "uses_full_history": args.refresh_history,
                "reranker": reranker,
            }, candidate, compress=3)
            candidate.replace(args.artifact)
    for name, metrics in results["metrics"].items():
        print(name, {key: value for key, value in metrics.items() if key != "segments"})


if __name__ == "__main__":
    main()
