"""
The retention killer case: an aggregate (the view an LLM gets from totals) says
the product got WORSE; the reconciled rate/mix engine proves it didn't.

    python scripts/killer_case.py

Two deterministic scenarios on the SAME retention pack (trees/retention.yaml),
user-period grain (1 row = 1 active user in a period):

  Dataset A — Simpson on retention. Overall retention falls 62.5% -> 59.25%, yet
      EVERY cohort's own retention rose (organic 70->72, paid 45->47, referral
      60->61). The drop is pure MIX: acquisition tilted toward paid, the lowest-
      retention cohort. The aggregate misleads; the rate/mix split (rate +1.75pp,
      mix -5.0pp, summing exactly to the move) localizes the cause to the mix.

  Dataset B — off-tree driver. Retention falls 61.5% -> 58.0%, but the cause sits
      in cohort=NULL rows (a delivery_partner shift in one region) the tree does
      not model. The cohort rate/mix split reconciles to ~0, so the engine
      ABSTAINS instead of blaming a cohort at random.

No DB required: runs on the bundled deterministic synthetic data, which is the
same data scripts/seed_retention.py loads into Postgres.
"""
from __future__ import annotations
import sys
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from inferah_engine import investigate, render, narrate, SyntheticSource
from inferah_engine.loader import load_pack
from inferah_engine.synthetic import make_retention_simpson, make_retention_offtree

PACK = load_pack(str(REPO / "trees" / "retention.yaml"))


def _aggregate_view(src) -> tuple[float, float]:
    """What a naive analyst (or an LLM handed the totals) sees: one blended
    retention number per period, with no idea it's a composition of cohorts."""
    return (src.aggregate("0", "retention_rate"),
            src.aggregate("1", "retention_rate"))


def _print_aggregate(b: float, c: float) -> None:
    move = (c - b) * 100
    print("NAIVE AGGREGATE (the totals an LLM would reason over):")
    print(f"    retention   baseline {b*100:5.2f}%   ->   current {c*100:5.2f}%"
          f"   ({move:+.2f}pp)")
    verdict = ("retention is DOWN — looks like the product/experience got worse."
               if move < 0 else "retention is up.")
    print(f"    a totals-only read concludes: {verdict}\n")


def _section(title: str, gen) -> None:
    print("=" * 74)
    print(title)
    print("=" * 74)
    src = SyntheticSource(gen(), PACK.measures)
    b, c = _aggregate_view(src)
    _print_aggregate(b, c)
    res = investigate(src, PACK.tree)
    print("RECONCILED ENGINE (rate vs mix, every step checked to add up):")
    print(render(res, metric_label="Retention"))
    print("\n> " + narrate(res, metric_label="Retention"))
    print()


def main() -> None:
    _section("DATASET A — Simpson on retention: aggregate misleads, mix is the cause",
             make_retention_simpson)
    print("    VERDICT: the aggregate blamed the product; the engine proves every\n"
          "    cohort actually retained BETTER (rate effect positive) and the drop is\n"
          "    a MIX shift toward a low-retention cohort — product is not at fault.\n")

    _section("DATASET B — off-tree driver: the engine ABSTAINS",
             make_retention_offtree)
    print("    VERDICT: the move lives in rows the tree can't see (a delivery_partner\n"
          "    shift in cohort=NULL rows). The cohort split can't reconcile, so the\n"
          "    engine refuses to localize — no false story, an honest 'unknown here'.\n")


if __name__ == "__main__":
    main()
