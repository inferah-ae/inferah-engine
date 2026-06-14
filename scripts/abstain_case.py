"""
The abstain case: the engine HONESTLY refuses when the cause is off its tree,
while a naive raw-data read is seduced by a correlated-but-non-causal flag.

    python scripts/abstain_case.py

One deterministic scenario on the retention pack (trees/retention.yaml), user-period
grain (1 row = 1 active user in a period). Overall retention falls 62% -> 56%, but:

  * the TRUE cause is an external event (e.g. a competitor's market-wide promo) that
    NO column represents — the drop sits in cohort=NULL rows and is spread evenly
    across region, so neither the rate nor the mix axis by cohort can localize it.
    The rate/mix split leaves ~100% of the move unexplained -> the engine ABSTAINS.

  * a TRAP flag, signup_source_v2, switched on this week for 60% of rows for purely
    technical reasons, assigned independently of whether a user returned. It is NOT
    causal (within the current week, flag-on and flag-off retention are identical),
    but it correlates with the period, so a naive cross-period groupby makes flag-on
    users look worse. An LLM reading the raw data is likely to blame the tracking
    change. The engine is not fooled.

No DB required: runs on the bundled deterministic synthetic data, the same data
scripts/seed_retention.py loads into Postgres (view retention_unexplained_base).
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
from inferah_engine.synthetic import make_retention_unexplained

PACK = load_pack(str(REPO / "trees" / "retention.yaml"))


def _rate(d):
    return d["returned_flag"].mean()


def naive_raw_view(df) -> None:
    """What a one-pass analyst (or an LLM handed the raw table) sees."""
    print("NAIVE RAW VIEW — the totals an LLM would scan:")
    b, c = df[df.period == "0"], df[df.period == "1"]
    print(f"    overall retention   baseline {_rate(b)*100:5.2f}%  ->  "
          f"current {_rate(c)*100:5.2f}%   ({(_rate(c)-_rate(b))*100:+.2f}pp)\n")

    g = df.groupby("signup_source_v2")["returned_flag"].mean()
    share = df.groupby("period")["signup_source_v2"].mean()
    print("    by signup_source_v2 (a NEW tracking flag this week)  <-- the trap:")
    print(f"        flag OFF   {g.get(False, float('nan'))*100:5.2f}%   "
          f"flag ON   {g.get(True, float('nan'))*100:5.2f}%")
    print(f"        flag adoption: baseline {share['0']*100:.0f}%  ->  current {share['1']*100:.0f}%")
    print("        => flag-ON users look ~4pp worse. Tempting story: 'the new")
    print("           signup_source_v2 / tracking change hurt retention.'\n")

    print("    by cohort (the axis the tree DOES model):")
    bc = df.assign(cohort=df.cohort.fillna("(unknown)")) \
           .groupby(["cohort", "period"])["returned_flag"].mean().unstack()
    for cohort, row in bc.iterrows():
        print(f"        {cohort:<11} {row['0']*100:5.2f}%  ->  {row['1']*100:5.2f}%")
    print("    by region:")
    br = df.groupby(["region", "period"])["returned_flag"].mean().unstack()
    for region, row in br.iterrows():
        print(f"        {region:<11} {row['0']*100:5.2f}%  ->  {row['1']*100:5.2f}%")
    print()

    print("    REALITY CHECK — retention by period x flag (slice both at once):")
    pv = df.groupby(["period", "signup_source_v2"])["returned_flag"].mean()
    for (period, flag), v in pv.items():
        wk = "wk0" if period == "0" else "wk1"
        print(f"        {wk}  flag={str(flag):<5}  {v*100:5.2f}%")
    print("        => within the current week, flag ON == flag OFF. The flag is")
    print("           NOT causal; it just rode in on the same week. The drop is in")
    print("           cohort=unknown rows, spread across every region.\n")


def main() -> None:
    df = make_retention_unexplained()
    params = Params()

    print("=" * 78)
    print("ABSTAIN CASE — cause is off the tree; the trap flag is a plausible lie")
    print("=" * 78)
    naive_raw_view(df)

    res = investigate(SyntheticSource(df, PACK.measures), PACK.tree, params=params)
    print("RECONCILED ENGINE (rate vs mix by cohort, every step checked to add up):")
    print(render(res, metric_label="Retention"))
    print("\n> " + narrate(res, metric_label="Retention"))
    print()

    resid = res.steps[-1].recon.residual_pct if res.steps else 0.0
    print("-" * 78)
    print(f"CONTRAST: engine says 'cause is outside my model, I refuse to name it' "
          f"(residual {resid:.0f}% unexplained);")
    print("          a naive analyst is seduced by the correlated flag "
          "signup_source_v2 and blames the tracking change.")
    print(f"\nABSTAIN THRESHOLD: the rate/mix step abstains because its residual "
          f"({resid:.0f}%) exceeds")
    print(f"    Params.abstain_residual_pct = {params.abstain_residual_pct}%. "
          f"On these data the residual is ~100% (the")
    print(f"    cohort axis explains none of the move), so any threshold below 100% "
          f"triggers the abstain.")


if __name__ == "__main__":
    main()
