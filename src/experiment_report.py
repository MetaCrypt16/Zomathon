"""Summarize a checkout experiment export with one row per eligible cart."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def assign_variant(customer_key, experiment_id):
    """Use a stable customer or anonymous-session key across checkout updates."""
    bucket = hashlib.blake2b(f"{experiment_id}\0{customer_key}".encode(), digest_size=8).digest()
    return "treatment" if int.from_bytes(bucket, "big") % 2 else "control"


def summarize(rows):
    exposures = [row for row in rows if row["rail_shown"]]
    orders = [row for row in rows if row["ordered"]]
    recommended = sum(row["recommended_count"] for row in exposures)

    def divide(numerator, denominator):
        return numerator / denominator if denominator else None

    return {
        "carts": len(rows), "rail_impressions": len(exposures), "orders": len(orders),
        "acceptance_rate": divide(sum(row["add_ons"] for row in exposures), recommended),
        "attach_rate": divide(sum(row["add_ons"] > 0 for row in exposures), len(exposures)),
        "rail_order_share": divide(sum(row["rail_shown"] and row["add_ons"] > 0 for row in orders),
                                   len(orders)),
        "click_through_rate": divide(sum(row["rail_clicked"] for row in exposures), len(exposures)),
        "cart_to_order_rate": divide(len(orders), len(rows)),
        "abandonment_rate": divide(len(rows) - len(orders), len(rows)),
        "average_order_value": divide(sum(row["order_value"] for row in orders), len(orders)),
        "average_items_ordered": divide(sum(row["order_items"] for row in orders), len(orders)),
    }


def report(rows):
    by_variant = defaultdict(list)
    seen = set()
    assignments = {}
    for row in rows:
        key = row["cart_id"]
        assignment_key = row["assignment_key"]
        variant = row["variant"]
        if (key in seen or variant not in ("control", "treatment")
                or assignments.setdefault(assignment_key, variant) != variant):
            raise ValueError("Expected unique carts and a consistent experiment assignment per key.")
        seen.add(key)
        by_variant[variant].append(row)
    if set(by_variant) != {"control", "treatment"}:
        raise ValueError("The export must contain finalized carts from both variants.")
    control, treatment = (summarize(by_variant[name]) for name in ("control", "treatment"))
    differences = {
        name: treatment[name] - value
        for name, value in control.items()
        if name not in ("carts", "rail_impressions", "orders")
        and value is not None and treatment[name] is not None
    }
    return {"control": control, "treatment": treatment, "treatment_minus_control": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path, help="Finalized checkout session export in JSONL")
    args = parser.parse_args()
    with args.sessions.open(encoding="utf-8") as source:
        print(json.dumps(report(json.loads(line) for line in source if line.strip()), indent=2))


if __name__ == "__main__":
    main()
