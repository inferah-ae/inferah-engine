"""
Run the deep food-delivery GMV pack against the LOCAL Postgres (not in-memory
synthetic). Loads trees/gmv_foodtech_deep.yaml, points a PostgresSource at the
computed base view `gmv_deep_base`, and prints the reconciled walk.

Prereqs (see README "Local Postgres"):
    docker compose up -d
    psql "$INFERAH_PG_URL" -f sql/schema.sql
    python scripts/seed_postgres.py

Then:
    python scripts/run_on_postgres.py

Expected: GMV down ~10.7%, localized to Metro, AOV carries it, the −Discount term
moves, PromoPenetration carries the discount, and the rate/mix split by cuisine
lands on MIX — every step reconciling.
"""
from __future__ import annotations
import os

from inferah_engine.loader import load_pack
from inferah_engine.datasource import PostgresSource
from inferah_engine.engine import investigate, render, narrate

URL = os.environ.get(
    "INFERAH_PG_URL",
    "postgresql+psycopg2://inferah:inferah@localhost:5433/inferah",
)


def main() -> None:
    pack = load_pack("trees/gmv_foodtech_deep.yaml")
    src = PostgresSource(
        url=URL,
        base_view="gmv_deep_base",
        period_col="day",
        periods={"0": ("2026-05-04", "2026-05-11"),
                 "1": ("2026-05-11", "2026-05-18")},
        measures=pack.measures,
    )
    res = investigate(src, pack.tree)
    print(render(res, metric_label="GMV"))
    print("\n> " + narrate(res, metric_label="GMV"))


if __name__ == "__main__":
    main()
