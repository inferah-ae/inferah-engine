"""
Deterministic seeder for the retention pack (trees/retention.yaml).

Loads BOTH retention scenarios straight from the synthetic generators — so the
Postgres tables are byte-for-byte identical to what SyntheticSource produces — and
writes them into one flat, user-period-grain table `retention_clean` (truncate +
insert, so it is idempotent). NO randomness: every row comes from explicit counters.

  dataset 'A' (make_retention_simpson):  overall retention FALLS 62.5%->59.25% yet
        every cohort's own rate ROSE — a pure MIX shift toward a low-retention
        cohort. The reconciled rate/mix split proves the product is not at fault.
  dataset 'B' (make_retention_offtree):  retention falls 61.5%->58.0%, but the
        cause lives in cohort=NULL rows (a delivery_partner shift) the tree can't
        see — the cohort split reconciles to ~0 and the engine ABSTAINS.
  dataset 'C' (make_retention_unexplained):  retention falls 62%->56%, but the
        cause is an external event NO column models; the move sits in cohort=NULL
        rows spread evenly across region, so the cohort rate/mix split leaves
        ~100% unexplained and the engine ABSTAINS. Carries the NON-causal trap
        flag signup_source_v2 (off->60% this period) to bait a naive analyst.

Also seeds rows the base views MUST drop (is_test=true and status='churned') with
wild values, so the discipline really cuts something.

    python scripts/seed_retention.py        # uses INFERAH_PG_DSN or the local default
"""
from __future__ import annotations
import os
import pathlib

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

DSN = os.environ.get(
    "INFERAH_PG_DSN",
    "host=localhost port=5433 dbname=inferah user=inferah password=inferah",
)

COLUMNS = [
    "row_id", "dataset", "day", "user_id", "cohort", "region",
    "delivery_partner", "signup_source_v2", "returned_next_period",
    "is_test", "status",
]


def _nullable(v):
    """pandas None / NaN -> SQL NULL (cohort is NULL for unmapped rows)."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    return v


def build_rows() -> list[tuple]:
    # imported lazily so the seeder works whether or not the package is installed
    from inferah_engine.synthetic import (make_retention_simpson,
                                          make_retention_offtree,
                                          make_retention_unexplained)
    rows: list[tuple] = []
    rid = 0
    for dataset, gen in (("A", make_retention_simpson),
                         ("B", make_retention_offtree),
                         ("C", make_retention_unexplained)):
        df = gen()
        for r in df.itertuples(index=False):
            rows.append((
                rid, dataset, r.day, r.user_id, _nullable(r.cohort),
                r.region, r.delivery_partner,
                bool(getattr(r, "signup_source_v2", False)),
                bool(r.returned_next_period), False, "active",
            ))
            rid += 1
        # rows the base views MUST drop — wild values so a leak would be obvious
        day0 = df["day"].iloc[0]
        for _ in range(300):                       # is_test = true
            rows.append((rid, dataset, day0, "test-user", "junk", "ZZ",
                         "junk", False, True, True, "active"))
            rid += 1
        for _ in range(200):                       # status != 'active'
            rows.append((rid, dataset, day0, "churned-user", "junk", "ZZ",
                         "junk", False, True, False, "churned"))
            rid += 1
    return rows


def main(dsn: str | None = None) -> None:
    rows = build_rows()
    insert = f"INSERT INTO retention_clean ({', '.join(COLUMNS)}) VALUES %s"
    with psycopg2.connect(dsn or DSN) as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE retention_clean")
            execute_values(cur, insert, rows, page_size=5000)
            cur.execute("SELECT count(*), "
                        "count(*) FILTER (WHERE NOT is_test AND status='active') "
                        "FROM retention_clean")
            total, clean = cur.fetchone()
        conn.commit()
    print(f"seeded {total:,} rows ({clean:,} active/non-test in the base views, "
          f"{total - clean:,} dropped by discipline)")


# ----------------------------- notebook helper -----------------------------
def _dsn_from_engine(engine) -> str:
    u = engine.url
    return (f"host={u.host or 'localhost'} port={u.port or 5432} "
            f"dbname={u.database} user={u.username} "
            f"password={u.password or ''}")


def _seeded(engine) -> bool:
    from sqlalchemy import text
    try:
        with engine.connect() as c:
            return (c.execute(text("SELECT count(*) FROM retention_clean")
                              ).scalar() or 0) > 0
    except Exception:
        return False


def ensure(engine, repo_root: str = ".") -> None:
    """Idempotent: apply sql/retention_schema.sql and seed all scenarios into the
    Postgres behind `engine`, reusing it if already populated. Keeps the notebook
    thin — one call after ensure_engine() and all retention views exist."""
    from sqlalchemy import text
    if _seeded(engine):
        return
    root = pathlib.Path(repo_root).resolve()
    sql = (root / "sql" / "retention_schema.sql").read_text()
    statements = [s.strip() for s in
                  "\n".join(ln.split("--", 1)[0] for ln in sql.splitlines()).split(";")
                  if s.strip()]
    with engine.begin() as c:
        for stmt in statements:
            c.execute(text(stmt))
    main(_dsn_from_engine(engine))


if __name__ == "__main__":
    main()
