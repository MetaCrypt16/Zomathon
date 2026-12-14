"""Local HTTP API for the cart add-on recommendation prototype."""

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import isfinite
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import UUID, uuid4

import joblib
import numpy as np


def item_ids(payload, field):
    values = payload.get(field)
    if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{field} must be a list of nonempty item IDs.")
    return list(dict.fromkeys(values))


class Recommender:
    def __init__(self, artifact, ranking):
        snapshot = joblib.load(artifact)
        if snapshot["version"] != 1:
            raise ValueError("Unsupported recommendation snapshot version.")
        self.version = snapshot["version"]
        self.snapshot_id = snapshot.get("snapshot_id", "initial")
        self.test_start_day = snapshot.get("test_start_day", 72)
        self.uses_full_history = snapshot.get("uses_full_history", False)
        self.history = snapshot["history"]
        self.reranker = snapshot["reranker"]
        self.ranking = ranking
        self.snapshot_day = max(self.history.last_day.values()) + 1
        self.ids = {
            field: {value: code for code, value in enumerate(values)}
            for field, values in snapshot["identifiers"].items()
        }
        self.products = snapshot["identifiers"]["product_id"]

    def recommend(self, payload):
        customer, vendor = payload.get("customer_id"), payload.get("vendor_id")
        if not isinstance(vendor, str) or not vendor:
            raise ValueError("vendor_id must be a nonempty string.")
        if customer is not None and (not isinstance(customer, str) or not customer):
            raise ValueError("customer_id must be a nonempty string or null.")
        cart = item_ids(payload, "cart_items")
        menu = item_ids(payload, "available_items") if "available_items" in payload else None
        limit = payload.get("n", 10)
        if type(limit) is not int or not 1 <= limit <= 50:
            raise ValueError("n must be an integer between 1 and 50.")
        timestamp = payload.get("timestamp")
        if not isinstance(timestamp, str):
            raise ValueError("timestamp must be an ISO 8601 timestamp with a UTC offset.")
        when = datetime.fromisoformat(timestamp)
        if when.tzinfo is None:
            raise ValueError("timestamp must include a UTC offset.")

        customer_code = self.ids["customer_id"].get(customer, -1)
        vendor_code = self.ids["vendor_id"].get(vendor, -1)
        product_codes = self.ids["product_id"]
        unseen = {
            item: len(self.products) + index
            for index, item in enumerate(item for item in dict.fromkeys(cart + (menu or []))
                                         if item not in product_codes)
        }
        unseen_by_code = {code: item for item, code in unseen.items()}
        codes = {item: product_codes.get(item, unseen.get(item)) for item in cart + (menu or [])}
        known_vendor = (0 <= vendor_code < self.history.vendor_counts.shape[0]
                        and self.history.vendor_counts.indptr[vendor_code + 1]
                        > self.history.vendor_counts.indptr[vendor_code])
        known_customer = customer_code in self.history.counts
        ranked, features, scores = self.history.rank(
            customer_code, vendor_code, np.asarray([codes[item] for item in cart], dtype=int),
            self.snapshot_day, when.hour, (when.weekday() + 1) % 7,
            cart_aware=self.ranking != "tifu",
            menu=None if menu is None else [codes[item] for item in menu],
        )
        algorithm = self.ranking
        score_type = "ranking_score"
        if len(ranked) and known_customer and known_vendor and self.ranking == "xgboost":
            scores = self.reranker.predict_proba(features)[:, 1]
            score_type = "model_probability"
        elif not known_vendor:
            algorithm = "menu_fallback" if menu is not None else "menu_required"
        elif not known_customer:
            algorithm = "restaurant_fallback"
        top = np.argsort(-scores, kind="stable")[:limit]
        return {
            "recommendation_id": str(uuid4()),
            "model_version": self.version,
            "snapshot_id": self.snapshot_id,
            "algorithm": algorithm,
            "score_type": score_type,
            "menu_source": "request" if menu is not None else "historical",
            "items": [
                {"item_id": str(self.products[code]) if code < len(self.products)
                 else unseen_by_code[code], "score": float(scores[index])}
                for index in top for code in [ranked[index]]
            ],
        }


def make_server(address, recommender, events):
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def record(self, entry):
            entry["received_at"] = datetime.now(timezone.utc).isoformat()
            with lock, events.open("a", encoding="utf-8") as log:
                log.write(json.dumps(entry) + "\n")

        def reply(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"status": "ok", "model_version": recommender.version})
            else:
                self.reply(404, {"error": "Unknown endpoint."})

        def do_POST(self):
            started = perf_counter()
            if self.path not in ("/recommendations", "/events"):
                self.reply(404, {"error": "Unknown endpoint."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ValueError("Request body must contain up to 65536 bytes of JSON.")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object.")
                if self.path == "/recommendations":
                    result = recommender.recommend(payload)
                    elapsed = (perf_counter() - started) * 1000
                    self.record({
                        "event": "generated", "recommendation_id": result["recommendation_id"],
                        "model_version": result["model_version"], "ranking": recommender.ranking,
                        "algorithm": result["algorithm"],
                        "snapshot_id": result["snapshot_id"], "latency_ms": elapsed,
                        "item_ids": [item["item_id"] for item in result["items"]],
                    })
                    self.reply(200, result)
                    return
                event = payload.get("event")
                if event not in ("impression", "click", "add_on", "checkout"):
                    raise ValueError("Expected impression, click, add_on, or checkout.")
                recommendation_id = str(UUID(str(payload.get("recommendation_id"))))
                entry = {
                    "event": event, "recommendation_id": recommendation_id,
                    "item_ids": item_ids(payload, "item_ids"),
                }
                if event == "checkout":
                    value = payload.get("order_value")
                    if (type(value) not in (int, float) or not isfinite(value) or value < 0):
                        raise ValueError("Checkout requires a nonnegative order_value.")
                    entry["order_value"] = value
                self.record(entry)
                self.reply(202, {"status": "recorded"})
            except ValueError as error:
                if self.path == "/recommendations":
                    self.record({"event": "recommendation_error", "status": 400})
                self.reply(400, {"error": str(error)})

    return ThreadingHTTPServer(address, Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=Path(".csao/model.joblib"))
    parser.add_argument("--events", type=Path, default=Path(".csao/events.jsonl"))
    parser.add_argument("--ranking", choices=("tifu", "cart", "xgboost"), default="xgboost")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    args.events.parent.mkdir(parents=True, exist_ok=True)
    with make_server(("127.0.0.1", args.port), Recommender(args.artifact, args.ranking),
                     args.events) as server:
        print(f"CSAO API listening on http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
