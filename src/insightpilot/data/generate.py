"""Generate a realistic synthetic e-commerce warehouse in SQLite.

The data contains deliberate, discoverable stories so the agents have something
real to find (and so the eval suite has ground truth):

1. From 2026-03-01, Electronics prices in the North region rise ~18% and
   North marketing spend is cut 40%. North Electronics demand drops sharply.
2. Home-category orders placed on the mobile channel have a much higher
   return rate than everything else.
3. Strong Nov/Dec seasonality with a late-November discount event.

Usage:  python -m insightpilot.data.generate [--db PATH] [--seed N]
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

START = date(2025, 1, 1)
END = date(2026, 6, 30)
SHOCK_DATE = pd.Timestamp("2026-03-01")

REGIONS = ["North", "South", "East", "West"]
REGION_P = [0.30, 0.25, 0.25, 0.20]
SEGMENTS = ["Consumer", "Small Business", "Enterprise"]
SEGMENT_P = [0.70, 0.22, 0.08]
CHANNELS = ["web", "mobile", "marketplace"]
CHANNEL_P = [0.50, 0.35, 0.15]
CATEGORIES = {  # category: (min list price, max list price, share of order lines)
    "Electronics": (80, 900, 0.22),
    "Home": (15, 250, 0.24),
    "Apparel": (10, 120, 0.26),
    "Beauty": (5, 80, 0.14),
    "Sports": (20, 300, 0.14),
}
SEASONALITY = {1: 0.85, 2: 0.85, 3: 0.95, 4: 0.95, 5: 1.0, 6: 1.0,
               7: 0.95, 8: 1.0, 9: 1.0, 10: 1.05, 11: 1.35, 12: 1.45}
MARKETING_BASE = {"search": 420.0, "social": 260.0, "email": 60.0}


def _products(rng: np.random.Generator) -> pd.DataFrame:
    rows, pid = [], 1
    for cat, (lo, hi, _) in CATEGORIES.items():
        for i in range(12):
            rows.append({
                "product_id": pid,
                "name": f"{cat} Item {i + 1:02d}",
                "category": cat,
                "list_price": round(float(rng.uniform(lo, hi)), 2),
            })
            pid += 1
    return pd.DataFrame(rows)


def _customers(rng: np.random.Generator, n: int) -> pd.DataFrame:
    span = (END - START).days
    offsets = rng.integers(-365, span - 30, size=n)
    signup = pd.Timestamp(START) + pd.to_timedelta(offsets, unit="D")
    return pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "signup_date": signup,
        "region": rng.choice(REGIONS, size=n, p=REGION_P),
        "segment": rng.choice(SEGMENTS, size=n, p=SEGMENT_P),
    })


def _orders(rng, customers: pd.DataFrame, products: pd.DataFrame, daily_base: float):
    days = pd.date_range(START, END, freq="D")
    cust_ids = customers["customer_id"].to_numpy()
    cust_region = customers["region"].to_numpy()
    propensity = rng.gamma(1.2, 1.0, size=len(cust_ids))
    propensity /= propensity.sum()

    cat_names = list(CATEGORIES)
    cat_p = np.array([CATEGORIES[c][2] for c in cat_names])
    by_cat = {
        c: (g["product_id"].to_numpy(), g["list_price"].to_numpy())
        for c, g in products.groupby("category")
    }

    orders, items, oid = [], [], 1
    for i, day in enumerate(days):
        trend = 1 + 0.25 * i / len(days)
        weekend = 1.12 if day.dayofweek >= 5 else 1.0
        n_orders = rng.poisson(daily_base * trend * SEASONALITY[day.month] * weekend)
        promo = day.month == 11 and day.day >= 20
        for ci in rng.choice(len(cust_ids), size=n_orders, p=propensity):
            shock = cust_region[ci] == "North" and day >= SHOCK_DATE
            channel = CHANNELS[rng.choice(3, p=CHANNEL_P)]
            lines, has_home = [], False
            for _ in range(1 + rng.poisson(0.7)):
                cat = cat_names[rng.choice(len(cat_names), p=cat_p)]
                if shock and cat == "Electronics" and rng.random() < 0.55:
                    continue  # demand lost after the price rise
                ids, prices = by_cat[cat]
                j = rng.integers(len(ids))
                price = prices[j] * rng.uniform(0.97, 1.03)
                if shock and cat == "Electronics":
                    price *= 1.18
                if promo and rng.random() < 0.6:
                    discount = 0.15
                elif rng.random() < 0.10:
                    discount = 0.05
                else:
                    discount = 0.0
                lines.append((oid, int(ids[j]), int(1 + rng.poisson(0.3)),
                              round(float(price), 2), discount))
                has_home |= cat == "Home"
            if not lines:
                continue
            p_return = 0.04 + (0.12 if has_home and channel == "mobile" else 0.0)
            r = rng.random()
            status = "cancelled" if r < 0.03 else "returned" if r < 0.03 + p_return else "completed"
            orders.append((oid, int(cust_ids[ci]), day, channel, status))
            items.extend(lines)
            oid += 1

    orders_df = pd.DataFrame(orders, columns=["order_id", "customer_id", "order_date",
                                              "channel", "status"])
    items_df = pd.DataFrame(items, columns=["order_id", "product_id", "quantity",
                                            "unit_price", "discount"])
    return orders_df, items_df


def _marketing(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for day in pd.date_range(START, END, freq="D"):
        for region, share in zip(REGIONS, REGION_P, strict=True):
            cut = 0.6 if region == "North" and day >= SHOCK_DATE else 1.0
            for channel, base in MARKETING_BASE.items():
                spend = base * share * 4 * SEASONALITY[day.month] * cut * rng.uniform(0.85, 1.15)
                rows.append((day, region, channel, round(spend, 2)))
    return pd.DataFrame(rows, columns=["date", "region", "channel", "spend"])


def generate(db_path: Path, seed: int = 42, n_customers: int = 5000,
             daily_orders: float = 45.0) -> dict[str, int]:
    """Build the database at ``db_path`` (overwriting it). Returns row counts."""
    rng = np.random.default_rng(seed)
    products = _products(rng)
    customers = _customers(rng, n_customers)
    orders, items = _orders(rng, customers, products, daily_orders)
    marketing = _marketing(rng)

    # A customer can't order before signing up.
    first_order = orders.groupby("customer_id")["order_date"].min()
    customers["signup_date"] = customers["signup_date"].combine(
        customers["customer_id"].map(first_order), lambda s, f: s if pd.isna(f) else min(s, f)
    )

    for df, col in ((customers, "signup_date"), (orders, "order_date"), (marketing, "date")):
        df[col] = pd.to_datetime(df[col]).dt.strftime("%Y-%m-%d")

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    tables = {"customers": customers, "products": products, "orders": orders,
              "order_items": items, "marketing_spend": marketing}
    with sqlite3.connect(db_path) as conn:
        for name, df in tables.items():
            df.to_sql(name, conn, index=False)
        conn.executescript("""
            CREATE INDEX idx_orders_date ON orders(order_date);
            CREATE INDEX idx_orders_customer ON orders(customer_id);
            CREATE INDEX idx_items_order ON order_items(order_id);
            CREATE INDEX idx_items_product ON order_items(product_id);
            CREATE INDEX idx_mkt_date ON marketing_spend(date);
        """)
    counts = {name: len(df) for name, df in tables.items()}
    log.info("Generated %s: %s", db_path, counts)
    return counts


def main() -> None:
    from insightpilot.config import get_settings

    parser = argparse.ArgumentParser(description="Generate the synthetic e-commerce database.")
    parser.add_argument("--db", type=Path, default=get_settings().db_path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = generate(args.db, seed=args.seed)
    print(f"Database written to {args.db}")
    for table, n in counts.items():
        print(f"  {table:<16} {n:>8,} rows")


if __name__ == "__main__":
    main()
