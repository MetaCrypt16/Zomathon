"""Exercise staging checkout, real recommender HTTP, and synthetic experiment reporting."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from urllib.request import Request, urlopen

import numpy as np

from experiment_report import assign_variant, report
from mock_checkout import Checkout, make_checkout_server
from serve_csao import Recommender, make_server


def post(server, path, body):
    request = Request(f"http://127.0.0.1:{server.server_port}{path}",
                      data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=5) as response:
        return json.load(response)


def start(server):
    server.RequestHandlerClass.log_message = lambda *_: None
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


def main():
    model = Recommender(Path(".csao/model.joblib"), "xgboost")
    vendor_code = int(np.diff(model.history.vendor_counts.indptr).argmax())
    vendor = list(model.ids["vendor_id"])[vendor_code]
    items = model.products[model.history.vendor_counts.getrow(vendor_code).indices][:40].tolist()
    menus = {vendor: dict.fromkeys(items, 5.0)}
    checks = []
    with TemporaryDirectory(dir=".csao") as temporary:
        directory = Path(temporary)
        with make_server(("127.0.0.1", 0), model, directory / "api.jsonl") as recommender:
            api_thread = start(recommender)
            endpoint = f"http://127.0.0.1:{recommender.server_port}"
            try:
                for mode in ("shadow", "experiment"):
                    checkout = Checkout(endpoint, menus, mode, directory / mode)
                    with make_checkout_server(("127.0.0.1", 0), checkout) as server:
                        thread = start(server)
                        try:
                            for variant in ("control", "treatment"):
                                key = next(str(i) for i in range(100)
                                           if assign_variant(str(i), "csao-staging") == variant)
                                body = {"vendor_id": vendor, "assignment_key": key, "items": items[:1]}
                                initial = post(server, "/cart", body)
                                body["cart_id"] = initial["cart_id"]
                                body["items"] = items[:2]
                                changed = post(server, "/cart", body)
                                body["items"] = items[1:2]
                                changed = post(server, "/cart", body)
                                assert changed["revision"] == 3
                                context = {"cart_id": body["cart_id"], "revision": changed["revision"]}
                                deadline = monotonic() + 5
                                while not (checkout.directory / "shadow.jsonl").exists() or not any(
                                    entry["cart_id"] == body["cart_id"] and entry["revision"] == 3
                                    for entry in map(json.loads, (checkout.directory / "shadow.jsonl")
                                                     .read_text(encoding="utf-8").splitlines())
                                ):
                                    assert monotonic() < deadline
                                    sleep(0.01)
                                rail = post(server, "/rail", context)["items"]
                                assert items[1] not in rail and set(rail).issubset(items)
                                if mode == "shadow" or variant == "control":
                                    assert rail == changed["items"]
                                else:
                                    assert rail != changed["items"]
                                post(server, "/impression", {**context, "items": rail})
                                if variant == "treatment":
                                    post(server, "/click", {**context, "item_id": rail[0]})
                                    post(server, "/add_on", {**context, "item_id": rail[0]})
                                    post(server, "/cart", {**body, "items": [items[1], rail[0]]})
                                finalized = post(server, "/finalize", {**context,
                                                                       "ordered": variant == "treatment"})
                                assert finalized["order_value"] == (10 if variant == "treatment" else 0)
                        finally:
                            server.shutdown()
                            thread.join()
                            checkout.pool.shutdown()
                    if mode == "shadow":
                        assert not (checkout.directory / "sessions.jsonl").exists()
                        checks.append("shadow cart changes preserve the existing rail")
                    else:
                        with (checkout.directory / "sessions.jsonl").open() as source:
                            results = report(map(json.loads, source))
                        assert results["control"]["abandonment_rate"] == 1
                        assert results["treatment"]["attach_rate"] == 1
                        checks.append("experiment rails, impression, click, attach, order and abandonment")
            finally:
                recommender.shutdown()
                api_thread.join()
    output = {"checks": checks, "data": "synthetic staging checkout; no customer traffic"}
    Path("reports/checkout_integration_results.json").write_text(json.dumps(output, indent=2) + "\n",
                                                         encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
