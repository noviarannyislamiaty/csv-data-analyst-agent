"""Generate the synthetic Brindlewood Outdoor Supply sales dataset.

Brindlewood Outdoor Supply is a fictional retailer. Every row is synthetic and
produced from a fixed random seed, so the file is reproducible byte-for-byte.

Usage:  python3 data/generate_data.py  [--rows 6000] [--seed 42] [--out data/brindlewood_sales.csv]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = {
    "North": ["Pinecrest", "Frostridge"],
    "South": ["Red Mesa", "Saltmarsh"],
    "East": ["Harborview", "Mapleton"],
    "West": ["Cedar Falls", "Granite Bay"],
    "Central": ["Prairie Hub", "Lakeside"],
}
REGION_WEIGHT = {"North": 0.17, "South": 0.19, "East": 0.21, "West": 0.26, "Central": 0.17}

PRODUCTS = {
    "Camping": [("Trailhead 2P Tent", 189.0), ("Ember Camp Stove", 64.0), ("Nightfall Sleeping Bag", 119.0)],
    "Hiking": [("Ridgeline Daypack", 79.0), ("Switchback Boots", 149.0), ("Summit Trekking Poles", 49.0)],
    "Climbing": [("Granite Harness", 69.0), ("Crux Climbing Shoes", 129.0), ("Belay Device Kit", 39.0)],
    "Cycling": [("Gravel Helmet", 89.0), ("Trail Bike Lights", 45.0), ("Hydration Frame Bag", 35.0)],
    "Water Sports": [("Riverbend Kayak Paddle", 99.0), ("Driftline Dry Bag", 29.0), ("Current PFD Vest", 74.0)],
    "Apparel": [("Windbreak Shell Jacket", 139.0), ("Merino Base Layer", 59.0), ("Trail Socks 3-Pack", 22.0)],
}
CATEGORY_WEIGHT = {"Camping": 0.22, "Hiking": 0.24, "Climbing": 0.10, "Cycling": 0.14,
                   "Water Sports": 0.12, "Apparel": 0.18}
# Seasonal multiplier by month for each category (summer-heavy for water sports, etc.)
SEASON = {
    "Camping": [0.6, 0.6, 0.8, 1.0, 1.3, 1.5, 1.6, 1.5, 1.1, 0.8, 0.7, 0.9],
    "Hiking": [0.7, 0.7, 0.9, 1.1, 1.3, 1.3, 1.3, 1.3, 1.2, 1.1, 0.8, 0.9],
    "Climbing": [0.8, 0.8, 1.0, 1.1, 1.2, 1.1, 1.1, 1.1, 1.2, 1.1, 0.9, 0.9],
    "Cycling": [0.5, 0.6, 0.9, 1.2, 1.4, 1.5, 1.5, 1.4, 1.2, 0.9, 0.6, 0.6],
    "Water Sports": [0.3, 0.3, 0.5, 0.8, 1.3, 1.9, 2.1, 1.9, 1.1, 0.6, 0.3, 0.3],
    "Apparel": [1.3, 1.1, 1.0, 0.9, 0.8, 0.7, 0.7, 0.8, 1.0, 1.2, 1.4, 1.7],
}


def generate(rows: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    cats = list(CATEGORY_WEIGHT)
    regions = list(REGION_WEIGHT)

    # Sample dates weighted by seasonality (averaged over categories) and mild 2025 growth.
    month_idx = dates.month.values - 1
    w = np.array([np.mean([SEASON[c][m] for c in cats]) for m in month_idx])
    w = w * np.where(dates.year.values == 2025, 1.12, 1.0)
    w = w / w.sum()
    order_dates = np.sort(rng.choice(dates.values, size=rows, p=w))

    records = []
    for i, d in enumerate(order_dates):
        d = pd.Timestamp(d)
        m = d.month - 1
        cw = np.array([CATEGORY_WEIGHT[c] * SEASON[c][m] for c in cats])
        category = cats[rng.choice(len(cats), p=cw / cw.sum())]
        region = regions[rng.choice(len(regions), p=np.array(list(REGION_WEIGHT.values())))]
        store = REGIONS[region][rng.integers(0, 2)]
        product, base_price = PRODUCTS[category][rng.integers(0, 3)]
        channel = "Online" if rng.random() < (0.38 if d.year == 2024 else 0.45) else "In-Store"
        customer_type = "Returning" if rng.random() < 0.58 else "New"
        unit_price = round(base_price * rng.uniform(0.95, 1.05), 2)
        discount = float(rng.choice([0.0, 0.0, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25]))
        # Discounts push volume up a bit (gives a real, modest correlation).
        lam = 1.6 + 6.0 * discount + (0.4 if channel == "In-Store" else 0.0)
        units = int(1 + rng.poisson(lam))
        revenue = round(units * unit_price * (1 - discount), 2)
        cost_ratio = rng.uniform(0.48, 0.62)
        cost = round(units * unit_price * cost_ratio, 2)
        profit = round(revenue - cost, 2)
        records.append({
            "order_id": f"BW-{100000 + i}",
            "order_date": d.strftime("%Y-%m-%d"),
            "region": region,
            "store": store,
            "category": category,
            "product": product,
            "channel": channel,
            "customer_type": customer_type,
            "units": units,
            "unit_price": unit_price,
            "discount": discount,
            "revenue": revenue,
            "cost": cost,
            "profit": profit,
        })
    return pd.DataFrame.from_records(records)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "brindlewood_sales.csv"))
    args = ap.parse_args()
    df = generate(args.rows, args.seed)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
