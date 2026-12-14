"""Summarize local recommendation logs by snapshot and routing path."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def monitor(events):
    segments = defaultdict(list)
    errors = 0
    for event in events:
        if event["event"] == "recommendation_error":
            errors += 1
        if event["event"] == "generated" and "latency_ms" in event:
            segments[(event["snapshot_id"], event["algorithm"])].append(event)

    return {
        "errors": errors,
        "snapshots": [
            {"snapshot_id": snapshot, "algorithm": algorithm, "requests": len(rows),
             "empty_recommendations": sum(not row["item_ids"] for row in rows),
             "p95_server_ranking_ms": float(np.percentile([row["latency_ms"] for row in rows], 95))}
            for (snapshot, algorithm), rows in sorted(segments.items())
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path, nargs="?", default=Path(".csao/events.jsonl"))
    args = parser.parse_args()
    with args.events.open(encoding="utf-8") as source:
        lines = (line for line in source if line.endswith("\n") and line.strip())
        print(json.dumps(monitor(json.loads(line) for line in lines), indent=2))
