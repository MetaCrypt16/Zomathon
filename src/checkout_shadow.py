"""Replay checkout updates through the recommendation API without displaying a rail."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, timedelta
from itertools import groupby
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from urllib.request import Request, urlopen
from urllib.error import URLError

import numpy as np

from monitor_csao import monitor
from serve_csao import Recommender, make_server


def observe_cart(endpoint, cart):
    """Call from shadow checkout integration. Failures leave checkout free to proceed."""
    request = Request(endpoint + "/recommendations", data=json.dumps(cart).encode(),
                      headers={"Content-Type": "application/json"})
    start = perf_counter()
    try:
        with urlopen(request, timeout=2) as response:
            result = json.load(response)
        return {"latency_ms": (perf_counter() - start) * 1000, "result": result}
    except (URLError, OSError, ValueError) as error:
        return {"latency_ms": (perf_counter() - start) * 1000, "error": type(error).__name__}


def replay_orders(path, cutoff, limit):
    orders = []
    with path.open(newline="", encoding="utf-8") as source:
        for _, group in groupby(csv.DictReader(source), key=lambda row: row["order_id"]):
            rows = list(group)
            first = rows[0]
            day = first["order_day"].split(maxsplit=1)[0]
            if not day.isdigit() or int(day) < cutoff:
                continue
            items = list(dict.fromkeys(row["product_id"] for row in rows if row["product_id"]))
            if len(items) < 2:
                continue
            orders.append((first, items))
            if len(orders) == limit:
                break
    return orders


def summarize(observations):
    good = [item for item in observations if "result" in item]
    timings = [item["latency_ms"] for item in observations]
    diversity = [len({row["item_id"] for row in item["result"]["items"]}) for item in good]
    recalls = [
        len(item["target"] & {row["item_id"] for row in item["result"]["items"]}) / len(item["target"])
        for item in good if item["target"]
    ]
    return {
        "requests": len(observations), "errors": len(observations) - len(good),
        "empty_recommendations": sum(not item["result"]["items"] for item in good),
        "no_eligible_items_in_historical_menu": sum(not item["historical_menu_has_items"]
                                                   for item in observations),
        "p50_ms": float(np.percentile(timings, 50)), "p95_ms": float(np.percentile(timings, 95)),
        "p99_ms": float(np.percentile(timings, 99)),
        "requests_over_300_ms": sum(value > 300 for value in timings),
        "max_ms": max(timings), "mean_distinct_recommendations": float(np.mean(diversity)) if good else None,
        "completed_basket_recall_at_10": float(np.mean(recalls)) if recalls else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=Path(".csao/model.joblib"))
    parser.add_argument("--orders", type=Path, default=Path("data/orders_sg.txt"))
    parser.add_argument("--products", type=Path, default=Path("data/products_sg.txt"))
    parser.add_argument("--output", type=Path, default=Path("reports/shadow_results.json"))
    parser.add_argument("--carts", type=int, default=400)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    model = Recommender(args.artifact, "xgboost")
    if model.uses_full_history:
        raise ValueError("Replay requires a historical benchmark snapshot to preserve the holdout.")
    orders = replay_orders(args.orders, model.test_start_day, args.carts)
    if not orders:
        raise ValueError("No eligible held-out orders were found.")
    vendors = {order["vendor_id"] for order, _ in orders}
    menus = defaultdict(list)
    with args.products.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["vendor_id"] in vendors and row["product_id"]:
                menus[row["vendor_id"]].append(row["product_id"])
    menus = {vendor: list(dict.fromkeys(items)) for vendor, items in menus.items()}

    with TemporaryDirectory(dir=args.artifact.parent) as temp:
        events = Path(temp) / "events.jsonl"
        with make_server(("127.0.0.1", 0), model, events) as server:
            server.RequestHandlerClass.log_message = lambda *_: None
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            endpoint = f"http://127.0.0.1:{server.server_port}"

            def checkout(entry):
                index, (order, items) = entry
                vendor = order["vendor_id"]
                customer = order["customer_id"]
                menu = menus.get(vendor, [])
                scenario = "historical_customer"
                if index % 10 == 0:
                    customer, scenario = None, "new_customer"
                elif index % 10 == 1:
                    vendor, scenario = f"shadow-vendor-{index}", "new_restaurant"
                    menu = [*menu, f"shadow-item-{index}"]
                elif model.ids["customer_id"].get(customer) not in model.history.counts:
                    scenario = "new_customer"
                vendor_code = model.ids["vendor_id"].get(vendor, -1)
                historical_menu = set()
                if 0 <= vendor_code < model.history.vendor_counts.shape[0]:
                    historical_menu = set(model.products[
                        model.history.vendor_counts.getrow(vendor_code).indices
                    ])
                # These stages represent an add followed by a remove. Menus are catalog proxies.
                observations = []
                weekday = date(2026, 1, 4) + timedelta(days=int(order["day_of_week"]))
                for cart in (items[:1], items[:2], items[1:2]):
                    result = observe_cart(endpoint, {
                        "customer_id": customer, "vendor_id": vendor, "cart_items": cart,
                        "available_items": menu, "timestamp": f"{weekday}T{order['order_time']}+08:00",
                    })
                    if "result" in result:
                        supplied = [row["item_id"] for row in result["result"]["items"]]
                        assert not set(supplied).intersection(cart)
                        assert set(supplied).issubset(menu) and len(supplied) == len(set(supplied))
                    observations.append({**result, "target": set(items) - set(cart),
                                         "scenario": scenario,
                                         "historical_menu_has_items": bool(historical_menu.difference(cart)),
                                         "menu_size": "small" if len(menu) < 25 else "large"})
                return observations

            try:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    observations = [item for checkout_results in pool.map(checkout, enumerate(orders))
                                    for item in checkout_results]
            finally:
                server.shutdown()
                worker.join()
        with events.open(encoding="utf-8") as source:
            server_report = monitor(json.loads(line) for line in source)

    segments = {}
    for field in ("scenario", "menu_size"):
        for value in sorted({item[field] for item in observations}):
            segments[f"{field}:{value}"] = summarize([item for item in observations if item[field] == value])
    report = {
        "carts": len(orders), "restaurants": len(vendors), "workers": args.workers,
        "menu_source": args.products.name, "overall": summarize(observations), "segments": segments,
        "server_monitor": server_report,
    }
    summary = json.dumps(report, indent=2)
    args.output.write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
