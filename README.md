# Zomathon Cart Add-On Recommender

Zomathon explores how to rank food items a customer might add at checkout. The main notebook uses Singapore order, product, and vendor data. It reports 1,709,414 unique training carts and 476,150 users.

## Project layout

| Folder | Contents |
| --- | --- |
| [src](src/) | Recommender, benchmarks, API, mock checkout, and verification commands |
| [data](data/) | Historical order, product, and vendor files |
| [reports](reports/) | Saved benchmark, latency, and integration results |
| [notebooks](notebooks/) | Original modelling experiments |
| [scripts](scripts/) | Snapshot refresh and rollback |
| [archive](archive/) | Notebook maintenance scripts, intermediate extracts, and CatBoost logs |

Run the commands below from the repository root. Local snapshots and runtime logs live in `.csao/`. The main historical notebook loads files from `../data/` when run from `notebooks/`. The LightGBM notebook uses its original Colab workflow with the dataset under `Zomathon/data/` in Drive.

## Cart-aware rail prototype

The cart-aware ranker adds historical co-purchase scores to TIFU-KNN scores and uses restaurant popularity to break ties. The benchmark compares retrieval alone with an XGBoost reranker on the same cart-aware candidates. It also replays successive cart states and reports held-out metrics by cart size, customer history, time of day, restaurant type, and candidate availability.

| Model | Precision@10 | Recall@10 | NDCG@10 |
| --- | ---: | ---: | ---: |
| TIFU-KNN | 8.61% | 62.38% | 0.4068 |
| Cart-aware retrieval | 8.51% | 61.95% | 0.4058 |
| Cart-aware retrieval + XGBoost | **8.72%** | **63.24%** | **0.4180** |

The cart-aware XGBoost benchmark gained 0.86 percentage points of Recall@10 over TIFU-KNN. Candidate recall stayed at about 88.3%, with 189 of 5,000 carts missing candidates when using the historical menu. The benchmark compares rankers on simulated carts and ranks all matching candidate lists. The API additionally routes cold-start requests to its menu and restaurant fallbacks. [Detailed results](reports/cart_benchmark_results.json)

Build the snapshot, verify the local API, and start the service from the workspace root. These commands use the existing project environment.

```powershell
.\myenv\Scripts\python.exe src/benchmark_cart.py --artifact .csao/model.joblib
.\myenv\Scripts\python.exe src/verify_csao.py
.\myenv\Scripts\python.exe src/serve_csao.py
```

Send `POST /recommendations` when the cart changes. Supply the current sellable menu in `available_items`. If omitted, the demo uses the historical catalog and identifies it in the response. New restaurants need a supplied menu. Newly listed items can be returned from that menu with a zero history score. Supply the timestamp in the restaurant's local offset so meal time is interpreted correctly. User recency uses the frozen snapshot because the dataset provides relative days rather than calendar dates.

```json
{
  "customer_id": "f374c8c54c",
  "vendor_id": "21830106",
  "cart_items": ["f245bdf79350"],
  "available_items": ["f245bdf79350", "146127be77d4", "6c108c0fb2b9"],
  "timestamp": "2026-01-01T19:03:03+08:00",
  "n": 10
}
```

The response includes ranked item IDs, scores, a score type, and a recommendation ID. Use `--ranking tifu`, `--ranking cart`, or `--ranking xgboost` to select the local model. Heuristic ranking scores and model probabilities have different interpretations.

The local HTTP verification ran 200 requests with eight concurrent clients and recorded **196 ms p95**, with zero failures. It also checked updated carts, menu restrictions, cold starts, and linked event logging. This loopback workload used one restaurant and repeat customers. [Verification results](reports/local_api_results.json)

Send `POST /events` with the recommendation ID, `event` (`impression`, `click`, `add_on`, or `checkout`), and `item_ids`. Checkout events also require `order_value`. The service writes local JSONL events in `.csao/events.jsonl`. A live experiment still needs checkout integration, experiment assignments, and control-group exposure and outcome logging.

### Shadow checkout and operations

Run `python src/checkout_shadow.py` to replay add and remove actions from later completed orders. The runner uses the export in `data/products_sg.txt` as a menu proxy, calls the full local HTTP path, and writes `reports/shadow_results.json` with failures, empty results, latency, and completed-basket recall by scenario and menu size. These historical orders supply simulated targets. The replay cannot measure offer acceptance or category diversity.

The final replay sent 1,200 requests across 400 carts and 340 source restaurants with eight concurrent clients. It observed 118 ms p95, 127 ms p99, four requests over 300 ms, zero errors, and zero empty lists with the exported menus. The history-only menu would have had no eligible items on 136 of those requests, including 120 requests for simulated new restaurants. [Replay results](reports/shadow_results.json)

For checkout integration, call `checkout_shadow.observe_cart` from an existing background worker after each item addition or removal. Provide the current sellable menu and discard the response during shadow mode. Keep calls off the checkout request path and reuse the existing checkout flow if the recommendation service fails. The repository does not include the real checkout or menu service.

Run `python src/monitor_csao.py` to summarize generated results, validation errors, empty lists, and internal ranking latency by snapshot and routing path. Use the shadow report for client-observed latency. The built-in monitor covers local JSONL logs. In deployment, ship these events alongside checkout request failures to the existing monitoring system.

Run the refresh command from a scheduler after the refreshed order and restaurant exports arrive. It validates on held-out carts, then builds serving features from the full export and atomically publishes a new serving snapshot. Unchanged inputs skip retraining. Restart the service after publication to load the new snapshot. The historical benchmark snapshot stays available for leakage-free replays.

```powershell
.\scripts\refresh_csao.ps1 -Orders path\to\orders.csv -Vendors path\to\vendors.csv
python src/serve_csao.py --artifact .csao/serving/model.joblib
```

### Live experiment handoff

Use `experiment_report.assign_variant` to persist an assignment per stable customer or anonymous-session key for this experiment. Serve the existing rail to control and the cart-aware rail to treatment. Export one finalized record for every eligible cart in either variant, including carts that never showed a rail or converted. Use the same impression and attribution rules in both groups.

The JSONL report expects `cart_id`, `assignment_key`, `variant`, `rail_shown`, `rail_clicked`, `recommended_count`, `add_ons`, `ordered`, `order_value`, and `order_items`. Count recommended items and accepted add-ons under the same exposure rule. Write Boolean flags for exposure, clicks, and conversion, and zero counts and value when applicable. Finalize abandonment after the same observation window for both variants. Use a common currency for order values.

Run `python src/experiment_report.py sessions.jsonl` to compare acceptance, attach rate, rail order share, CTR, cart-to-order rate, abandonment, AOV, and items ordered. The output reports group averages and observed differences. A live experiment still needs traffic, an agreed sample size and observation window, and uncertainty estimates for decisions.

### Local staging checkout

Run `python src/serve_csao.py` on port 8000 and `python src/mock_checkout.py --menu menu.json` on port 8001. The menu file maps vendor IDs to sellable item IDs and prices, for example `{"restaurant":{"item-a":5.0,"item-b":3.0}}`. Shadow mode returns the mock checkout's existing menu-ordered rail and records the background recommendation separately. The worker queue is bounded and replies for stale cart revisions are discarded.

Send `POST /cart` with `vendor_id`, `assignment_key`, and `items`. Retain the returned `cart_id` for updates. In local experiment mode (`--mode experiment`), poll `POST /rail` with `cart_id` and `revision`, and log the displayed list through `POST /impression`. Send `item_id` with `POST /click` and `POST /add_on`, then update the cart with the new items. Finalize every cart with `POST /finalize` and an explicit `ordered` flag. The staging checkout uses in-memory cart state and exports finalized experiment carts to `.csao/checkout/sessions.jsonl`.

Run `python src/verify_checkout.py` to exercise both modes and the experiment report with synthetic sessions. Release refreshes require held-out Recall@10 at least as high as the TIFU-KNN baseline and save the previous model. Run `.\scripts\rollback_csao.ps1` and restart the service to restore it. Before enabling a live treatment, verify staging load and menu correctness, and agree on sample size, observation window, and conversion and abandonment guardrails with the checkout owner.

## Earlier notebook experiments

| Approach | What it tested | Recorded result |
| --- | --- | --- |
| Global popularity | Recommend the most frequently ordered items across the dataset. | 0.26% Recall@10 in the hybrid notebook's baseline comparison. |
| TIFU-KNN | Generate personalized candidates from time-weighted purchase histories and similar customers. | 45.40% Recall@10 in the same comparison. |
| TIFU-KNN + XGBoost | Rerank the personalized candidates with nine features covering user recency, meal time, cart size and value, item price and popularity, chain status, cuisine, and geohash. | About 67.3% Recall@10 and 0.9165 ROC-AUC in the saved outputs. The reranker was scored on its training rows. |
| Contextual LightGBM | Train a separate model on labeled candidates from partial carts. The notebook generated about 10.3 million candidate rows and split them by query. | 0.7724 ROC-AUC and 98.91% Recall@10 under its own candidate and evaluation setup. |
| CatBoost | Record a 100-iteration training run. | Training log loss decreased from 0.6701 to 0.4534. The log contains only training metrics. |

## Shared held-out benchmark

The benchmark builds purchase histories and restaurant catalogs from the earliest date window, fits both rerankers on the middle window, and evaluates them on a later window. The history snapshot stays fixed. Each query reveals a random nonempty subset of a completed order's distinct items and treats the remaining items as targets.

TIFU-KNN ranks at most 50 candidates from the order's restaurant using historical purchases, with restaurant popularity as the cold-start fallback. XGBoost and LightGBM rerank those same candidates using the same nine features. Both Recall@10 and NDCG@10 account for targets that candidate generation misses. The benchmark uses one reproducible sample and fixed model settings.

### Results

The run used days 0–55 for history, days 56–71 for fitting on 8,000 sampled carts, and day 72 onward for evaluation on 5,000 sampled carts.

| Model | Recall@10 | NDCG@10 |
| --- | ---: | ---: |
| TIFU-KNN | **62.83%** | 0.4096 |
| TIFU-KNN + XGBoost | 62.72% | 0.4170 |
| TIFU-KNN + LightGBM | 62.71% | **0.4173** |

Keep TIFU-KNN as the default if the goal is to recover as many target items as possible in the top ten. Both rerankers put relevant items slightly higher in the list by NDCG@10. The difference between the two rerankers is small in this run. The shared candidate pool recovered 87.92% of targets on average, and 189 test carts had no candidates. See the [full results](reports/evaluation_results.json).

Run from the workspace root with Python and pandas, NumPy, SciPy, scikit-learn, XGBoost, and LightGBM installed.

```powershell
python src/evaluate_recommenders.py
```

## Experiment files

- [Main hybrid notebook](notebooks/code1.ipynb) covers data exploration, candidate generation, reranking, and baseline comparisons. It also contains a local restaurant-popularity fallback and an order-value simulation.
- [LightGBM notebook](notebooks/Untitled20.ipynb) contains the separate partial-cart experiment.
- [CatBoost training log](archive/catboost_info/catboost_training.json) records the training run.

