"""Run a staging checkout against a local CSAO recommendation endpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import BoundedSemaphore, Lock
from uuid import uuid4

from checkout_shadow import observe_cart
from experiment_report import assign_variant


class Checkout:
    def __init__(self, endpoint, menus, mode, directory):
        self.endpoint, self.menus, self.mode = endpoint, menus, mode
        self.carts, self.lock = {}, Lock()
        self.pool = ThreadPoolExecutor(max_workers=8)
        self.slots = BoundedSemaphore(32)
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory

    def log(self, name, event):
        with (self.directory / name).open("a", encoding="utf-8") as file:
            file.write(json.dumps(event) + "\n")

    def recommend(self, cart_id, revision, payload):
        try:
            observation = observe_cart(self.endpoint, payload)
            with self.lock:
                cart = self.carts[cart_id]
                fresh = cart["revision"] == revision and not cart["finalized"]
                result = observation.get("result")
                self.log("shadow.jsonl", {
                    "cart_id": cart_id, "revision": revision, "stale": not fresh,
                    "variant": cart["variant"], "latency_ms": observation["latency_ms"],
                    "error": observation.get("error"), "items": len(result["items"]) if result else 0,
                })
                if fresh and result and self.mode == "experiment" and cart["variant"] == "treatment":
                    cart["rail"] = [row["item_id"] for row in result["items"]] or cart["rail"]
        finally:
            self.slots.release()

    def handle(self, route, body):
        with self.lock:
            if route == "/cart":
                return self.update(body)
            cart = self.carts.get(body.get("cart_id"))
            if cart is None or cart["finalized"]:
                raise ValueError("Expected an open cart_id.")
            if route == "/rail":
                if body.get("revision") != cart["revision"]:
                    raise ValueError("The cart has changed.")
                cart["offered"].add(tuple(cart["rail"]))
                return {"items": cart["rail"], "revision": cart["revision"]}
            if route in ("/impression", "/click", "/add_on"):
                if body.get("revision") != cart["revision"]:
                    raise ValueError("The cart has changed.")
                if route == "/impression":
                    items = body.get("items")
                    if (not isinstance(items, list) or any(not isinstance(item, str) for item in items)
                            or tuple(items) not in cart["offered"]):
                        raise ValueError("Impression items must match a rail offered for this revision.")
                    cart["seen"].update(items)
                else:
                    item = body.get("item_id")
                    if item not in cart["seen"]:
                        raise ValueError("The item must have been shown on this cart.")
                    if route == "/click":
                        cart["clicked"] = True
                    else:
                        cart["added"].add(item)
                return {"recorded": True}
            if route != "/finalize" or type(body.get("ordered")) is not bool:
                raise ValueError("Finalize requires an explicit ordered Boolean.")
            ordered = body["ordered"]
            prices = self.menus[cart["vendor"]]
            items = cart["items"]
            row = {
                "cart_id": body["cart_id"], "assignment_key": cart["key"], "variant": cart["variant"],
                "rail_shown": bool(cart["seen"]), "rail_clicked": cart["clicked"],
                "recommended_count": len(cart["seen"]), "add_ons": len(cart["added"]),
                "ordered": ordered, "order_items": len(items) if ordered else 0,
                "order_value": round(sum(prices[item] for item in items), 2) if ordered else 0,
            }
            if self.mode == "experiment":
                self.log("sessions.jsonl", row)
            cart["finalized"] = True
            return row

    def update(self, body):
        vendor, items, key = body.get("vendor_id"), body.get("items"), body.get("assignment_key")
        menu = self.menus.get(vendor)
        if (menu is None or not isinstance(key, str) or not key or not isinstance(items, list)
                or any(not isinstance(item, str) or item not in menu for item in items)):
            raise ValueError("Supply a known vendor, assignment key, and sellable items.")
        cart_id = body.get("cart_id")
        if cart_id is None:
            cart_id = str(uuid4())
            self.carts[cart_id] = {
                "key": key, "vendor": vendor, "revision": 0, "finalized": False,
                "variant": "control" if self.mode == "shadow" else assign_variant(key, "csao-staging"),
                "seen": set(), "added": set(), "clicked": False,
            }
        cart = self.carts.get(cart_id)
        if not cart or cart["finalized"] or cart["key"] != key or cart["vendor"] != vendor:
            raise ValueError("Expected an open cart with the same assignment and vendor.")
        cart["revision"] += 1
        cart["items"] = items.copy()
        cart["rail"] = [item for item in menu if item not in items][:10]
        cart["offered"] = {tuple(cart["rail"])}
        payload = {
            "vendor_id": vendor, "cart_items": items, "available_items": list(menu),
            "customer_id": body.get("customer_id"),
            "timestamp": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        }
        if self.slots.acquire(blocking=False):
            self.pool.submit(self.recommend, cart_id, cart["revision"], payload)
        else:
            self.log("shadow.jsonl", {"cart_id": cart_id, "revision": cart["revision"],
                                     "error": "shadow_queue_full"})
        return {"cart_id": cart_id, "revision": cart["revision"], "variant": cart["variant"],
                "items": cart["rail"]}


def make_checkout_server(address, checkout):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path not in ("/cart", "/rail", "/impression", "/click", "/add_on", "/finalize"):
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 65536:
                    raise ValueError("Expected a JSON object under 64 KiB.")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object.")
                reply, status = checkout.handle(self.path, body), 200
            except (ValueError, TypeError) as error:
                reply, status = {"error": str(error)}, 400
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return ThreadingHTTPServer(address, Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--menu", type=Path, required=True, help="JSON vendor to ordered item-price maps")
    parser.add_argument("--mode", choices=("shadow", "experiment"), default="shadow")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path(".csao/checkout"))
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    checkout = Checkout(args.endpoint, json.loads(args.menu.read_text(encoding="utf-8")),
                        args.mode, args.output)
    try:
        with make_checkout_server(("127.0.0.1", args.port), checkout) as server:
            server.serve_forever()
    finally:
        checkout.pool.shutdown()
