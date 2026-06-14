"""
The HONEST abstain: the cause is entirely OUTSIDE the data, so neither a naive look
at the raw rows nor the engine's decomposition can localize it — and the engine says
so, instead of inventing a culprit.

    python scripts/abstain_honest.py

One deterministic scenario on the retention pack (trees/retention.yaml), user-period
grain (1 row = 1 active user in a period). Overall retention falls 62% -> 56%, and the
drop is EQUALLY PRESENT everywhere the data can see:

  * within every cohort, retention falls a uniform ~6pp (organic 70->64, paid 45->39,
    referral 60->54);
  * within every region, the same uniform ~6pp fall;
  * the cohort mix is unchanged, and there are NO NULL/unmapped rows, NO special groups
    and NO deceptive flags. The cause is honestly absent from the data.

The true cause is a market-wide external event (a competitor, a season) represented by
no column at all. The rate/mix split reconciles EXACTLY (rate effect = the whole move,
mix ~ 0), but the rate effect is spread evenly across every cohort — no segment holds
a majority of it — so the engine ABSTAINS (the diffuse-abstain policy) rather than
confidently blaming 'the product', which is exactly what a naive within-cohort read,
seeing every cohort down, would conclude.

No DB required: runs on the bundled deterministic synthetic data.
"""
from __future__ import annotations
import sys
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from inferah_engine import investigate, render, narrate, SyntheticSource
from inferah_engine.engine import Params
from inferah_engine.loader import load_pack
from inferah_engine.synthetic import make_retention_external

PACK = load_pack(str(REPO / "trees" / "retention.yaml"))


def _rate(d):
    return d["returned_flag"].mean()


def naive_raw_view(df) -> None:
    """What a one-pass analyst (or an LLM handed the raw table) sees."""
    print("NAIVE RAW VIEW — the totals an LLM would scan:")
    b, c = df[df.period == "0"], df[df.period == "1"]
    print(f"    overall retention   baseline {_rate(b)*100:5.2f}%  ->  "
          f"current {_rate(c)*100:5.2f}%   ({(_rate(c)-_rate(b))*100:+.2f}pp)\n")

    print("    by cohort (the axis the tree models):")
    bc = df.groupby(["cohort", "period"])["returned_flag"].mean().unstack()
    for cohort, row in bc.iterrows():
        print(f"        {cohort:<11} {row['0']*100:5.2f}%  ->  {row['1']*100:5.2f}%"
              f"   ({(row['1']-row['0'])*100:+.1f}pp)")
    print("    by region:")
    br = df.groupby(["region", "period"])["returned_flag"].mean().unstack()
    for region, row in br.iterrows():
        print(f"        {region:<11} {row['0']*100:5.2f}%  ->  {row['1']*100:5.2f}%"
              f"   ({(row['1']-row['0'])*100:+.1f}pp)")
    print("        => EVERY cohort and EVERY region falls by the same ~6pp, and the mix")
    print("           is unchanged. A naive read concludes 'every cohort got worse, so")
    print("           the product regressed' — a confident, plausible, and false cause.\n")


def main() -> None:
    df = make_retention_external()
    params = Params()

    print("=" * 78)
    print("HONEST ABSTAIN — the cause is outside the data; it is not localizable at all")
    print("=" * 78)
    naive_raw_view(df)

    res = investigate(SyntheticSource(df, PACK.measures), PACK.tree, params=params)
    print("RECONCILED ENGINE (rate vs mix by cohort, every step checked to add up):")
    print(render(res, metric_label="Retention"))
    print("\n> " + narrate(res, metric_label="Retention"))
    print()

    last = res.steps[-1]
    print("-" * 78)
    print("CONTRAST: the move reconciles perfectly (rate effect = the whole drop, mix ~ 0),")
    print("          yet it is spread EVENLY across every cohort — no segment concentrates")
    print("          it. The engine refuses to name a culprit; a naive analyst at best says")
    print("          'retention is falling everywhere', at worst blames 'the product' or a")
    print("          cohort at random. The real cause is a market-wide event no column holds.")
    print()
    print("ABSTAIN CONDITION on these data: this is NOT a residual abstain — the rate/mix")
    print(f"    split reconciles exactly (residual {last.recon.residual_pct:.0f}%). It is the")
    print(f"    DIFFUSE abstain: the within-cohort rate effect wins, but the largest single")
    print(f"    cohort holds only ~50% of it, below Params.concentration_min = "
          f"{params.concentration_min*100:.0f}%.")
    print(f"    Because no cohort owns a majority of the move, the engine cannot localize it")
    print(f"    to any modeled dimension and abstains (opt-in via the rate node's")
    print(f"    abstain_if_diffuse policy in trees/retention.yaml).")


if __name__ == "__main__":
    main()
