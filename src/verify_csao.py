"""Exercise the local CSAO HTTP API and record end-to-end request timings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from urllib.request import Request, urlopen

import numpy as np

from serve_csao import Recommender, make_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=Path(".csao/model.joblib"))
    parser.add_argument("--output", type=Path, default=Path("reports/local_api_results.json"))
    parser.add_argument("--ranking", choices=("tifu", "cart", "xgboost"), default="xgboost")
    args = parser.parse_args()
    model = Recommender(args.artifact, args.ranking)
    vendor = int(np.diff(model.history.vendor_counts.indptr).argmax())
    reverse_vendors = list(model.ids["vendor_id"])
    reverse_customers = list(model.ids["customer_id"])
    menu = model.products[model.history.vendor_counts.getrow(vendor).indices].tolist()
    menu.append("verification-new-item")
    customers = sorted(model.history.counts, key=model.history.counts.get, reverse=True)[:50]
    payload = {
        "vendor_id": reverse_vendors[vendor], "customer_id": reverse_customers[customers[0]],
        "cart_items": menu[:1], "available_items": menu, "timestamp": "2026-01-01T12:00:00+08:00",
    }

    with TemporaryDirectory(dir=args.artifact.parent) as temp:
        events = Path(temp) / "events.jsonl"
        with make_server(("127.0.0.1", 0), model, events) as server:
            server.RequestHandlerClass.log_message = lambda *_: None
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            base = f"http://127.0.0.1:{server.server_port}"

            def request(path, body=None):
                data = None if body is None else json.dumps(body).encode()
                with urlopen(Request(base + path, data=data, headers={
                    "Content-Type": "application/json",
                }), timeout=10) as response:
                    return json.load(response)

            def recommendations(body):
                return request("/recommendations", body)

            try:
                assert request("/health")["status"] == "ok"
                first = recommendations(payload)
                first_items = [item["item_id"] for item in first["items"]]
                assert len(first_items) == 10 and set(first_items).issubset(menu)
                assert menu[0] not in first_items
                updated = recommendations({**payload, "cart_items": [menu[0], first_items[0]]})
                assert first_items[0] not in {item["item_id"] for item in updated["items"]}
                cold = recommendations({**payload, "customer_id": None})
                assert cold["algorithm"] == "restaurant_fallback" and cold["items"]
                new_vendor = recommendations({
                    **payload, "vendor_id": "verification-new-vendor",
                    "available_items": ["verification-new-item"],
                })
                assert new_vendor["algorithm"] == "menu_fallback"
                assert new_vendor["items"][0]["item_id"] == "verification-new-item"
                assert not recommendations({**payload, "available_items": []})["items"]
                for event in ("impression", "click", "add_on", "checkout"):
                    receipt = request("/events", {
                        "event": event, "recommendation_id": first["recommendation_id"],
                        "item_ids": first_items[:1], "order_value": 20,
                    })
                    assert receipt["status"] == "recorded"
                recorded = [json.loads(line) for line in events.read_text().splitlines()]
                linked = [entry for entry in recorded
                          if entry["recommendation_id"] == first["recommendation_id"]]
                assert [entry["event"] for entry in linked] == [
                    "generated", "impression", "click", "add_on", "checkout",
                ]
                assert linked[-1]["order_value"] == 20

                def timed(index):
                    customer = reverse_customers[customers[index % len(customers)]]
                    body = {**payload, "customer_id": customer, "cart_items": [menu[index % 30]]}
                    start = perf_counter()
                    result = recommendations(body)
                    elapsed = (perf_counter() - start) * 1000
                    assert len(result["items"]) == 10
                    return elapsed

                count, workers = 200, 8
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    times = list(pool.map(timed, range(count)))
            finally:
                server.shutdown()
                worker.join()

    results = {
        "ranking": args.ranking, "requests": count, "client_workers": workers,
        "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
        "max_ms": max(times), "errors": 0,
        "checks": ["cart update", "available menu", "new customer", "new restaurant and item",
                   "empty menu", "impression, click, add-on and checkout logging"],
    }
    summary = json.dumps(results, indent=2)
    args.output.write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
