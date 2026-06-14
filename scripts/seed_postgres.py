"""
Deterministic seeder for the deep food-delivery GMV pack.

Generates an order-grain dataset over two weekly periods directly into
`orders_clean` (truncate + insert, so it is idempotent — re-running yields the
exact same table). NO randomness: every row is produced by explicit counters, so
the investigation is byte-for-byte reproducible.

The baked scenario is a textbook Simpson MIX shift:
  * orders are held EXACTLY flat period-over-period (21,000 delivered each week);
  * GMV falls ~10.7%, entirely inside city=Metro (Harbor is flat);
  * the within-cuisine promo RATE never changes (burgers 60%, pizza 10% in both
    weeks) — promos did not get more frequent or deeper anywhere;
  * the order MIX shifts toward burgers (the high-promo cuisine): share 40% → 80%,
    which lifts Metro's overall promo penetration 30% → 50% and drags AOV down.
So per-segment averages look flat; the whole story lives in the mix. The engine
walks WHERE → FACTOR(AOV) → COMPOSE(−Discount) → FACTOR(PromoPenetration) →
RATE/MIX(cuisine) and lands on the promo-penetration MIX leaf, reconciling at
every step.

Also seeds rows the base view MUST drop (is_test=true and status='cancelled')
with wild values, so the discipline really cuts something.

    python scripts/seed_postgres.py            # uses INFERAH_PG_DSN or the local default
"""
from __future__ import annotations
import os
import datetime as dt

import psycopg2
from psycopg2.extras import execute_values

DSN = os.environ.get(
    "INFERAH_PG_DSN",
    "host=localhost port=5433 dbname=inferah user=inferah password=inferah",
)

# --- per-order economics (identical across the whole frame; only the mix moves) ---
FOOD, DELIV, SERV, SMALL = 25.0, 3.0, 1.0, 0.0
DISCOUNT   = 14.0
NORMAL_GMV = FOOD + DELIV + SERV + SMALL          # 29  (food+delivery+service+small)
PROMO_GMV  = NORMAL_GMV - DISCOUNT                # 15
ITEMS      = 3

# two weekly windows; the run script queries [start, next_start)
WEEK_START = {"0": dt.date(2026, 5, 4), "1": dt.date(2026, 5, 11)}

# per-period (city, cuisine, order_type) -> order count.
# Metro: 20,000 orders/week held flat. burgers promo-rate 0.60, pizza 0.10 (BOTH weeks).
#   week 0 mix  burgers 40% / pizza 60%  -> penetration 0.30
#   week 1 mix  burgers 80% / pizza 20%  -> penetration 0.50   (pure MIX shift)
# Harbor: 1,000 orders/week, all normal sushi (a flat control city).
PLAN = {
    "0": {
        ("Metro",  "burgers", "promo"):  4800, ("Metro",  "burgers", "normal"):  3200,
        ("Metro",  "pizza",   "promo"):  1200, ("Metro",  "pizza",   "normal"): 10800,
        ("Harbor", "sushi",   "normal"):  1000,
    },
    "1": {
        ("Metro",  "burgers", "promo"):  9600, ("Metro",  "burgers", "normal"):  6400,
        ("Metro",  "pizza",   "promo"):   400, ("Metro",  "pizza",   "normal"):  3600,
        ("Harbor", "sushi",   "normal"):  1000,
    },
}

COLUMNS = [
    "order_id", "day", "country", "city", "cuisine", "channel", "signup_cohort",
    "order_type", "is_test", "status", "gmv_usd", "food_subtotal", "delivery_fee",
    "service_fee", "small_order_fee", "discount", "items_count", "is_promo",
    "user_id", "is_new", "is_resurrected", "is_retained", "returned_next_period",
]


def _cohort(uidx: int) -> str:
    """Deterministic, stable cohort partition: 20% new, 10% resurrected, 70% retained."""
    c = uidx % 10
    if c < 2:
        return "new"
    if c == 2:
        return "resurrected"
    return "retained"


def build_rows() -> list[tuple]:
    rows: list[tuple] = []
    oid = 0
    for period, week_start in WEEK_START.items():
        city_counter: dict[str, int] = {}   # 2 orders per user, disjoint across cities
        for (city, cuisine, otype), n in PLAN[period].items():
            promo = otype == "promo"
            gmv  = PROMO_GMV if promo else NORMAL_GMV
            disc = DISCOUNT  if promo else 0.0
            for i in range(n):
                k = city_counter.get(city, 0)
                city_counter[city] = k + 1
                uidx = k // 2                      # two orders share a user
                uid  = f"{city[:2].lower()}-{uidx}"  # stable across periods (same users return)
                co   = _cohort(uidx)
                day  = week_start + dt.timedelta(days=(i % 7))
                channel = "app" if (i % 2 == 0) else "web"   # exact 50/50 (every group is even)
                rows.append((
                    oid, day, "core", city, cuisine, channel,
                    f"2025Q{(uidx % 4) + 1}", otype, False, "delivered",
                    gmv, FOOD, DELIV, SERV, SMALL, disc, ITEMS, promo, uid,
                    co == "new", co == "resurrected", co == "retained",
                    co == "retained",
                ))
                oid += 1
        # rows the base view must DROP — wild values so a leak would be obvious
        for _ in range(800):                       # is_test = true
            rows.append((oid, week_start, "core", "Metro", "burgers", "app",
                         "2025Q1", "normal", True, "delivered",
                         9999.0, 9000.0, 500.0, 400.0, 99.0, 0.0, 99, False,
                         "test-user", False, False, False, False))
            oid += 1
        for _ in range(400):                       # status != 'delivered'
            rows.append((oid, week_start, "core", "Metro", "pizza", "web",
                         "2025Q1", "normal", False, "cancelled",
                         9999.0, 9000.0, 500.0, 400.0, 99.0, 0.0, 99, False,
                         "cxl-user", False, False, False, False))
            oid += 1
    return rows


def main() -> None:
    rows = build_rows()
    insert = (f"INSERT INTO orders_clean ({', '.join(COLUMNS)}) VALUES %s")
    with psycopg2.connect(DSN) as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE orders_clean")
            execute_values(cur, insert, rows, page_size=5000)
            cur.execute("SELECT count(*), count(*) FILTER (WHERE NOT is_test "
                        "AND status='delivered') FROM orders_clean")
            total, clean = cur.fetchone()
        conn.commit()
    print(f"seeded {total:,} rows ({clean:,} delivered/non-test in the base view, "
          f"{total - clean:,} dropped by discipline)")


if __name__ == "__main__":
    main()
