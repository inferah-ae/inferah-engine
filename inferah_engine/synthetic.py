"""
Synthetic but DETERMINISTIC data, so the engine runs with zero setup and the
same inputs always produce the same investigation. Three scenarios, one per
thing worth showing:

  make_orders()          GMV pack   — a MIX shift (Simpson): AOV falls because a
                                       promo flooded one region with cheap orders,
                                       per-order price unchanged.
  make_visits()          ACQ pack   — a RATE drop: paywall conversion fell within
                                       every traffic source; not localizable to one.
  make_orders_unmapped() GMV pack   — the drop hides in rows whose dimension is
                                       NULL, so the country split can't reconcile
                                       and the engine ABSTAINS instead of guessing.

  make_foodtech_deep()   DEEP pack  — order-grain rows covering the full
                                       GMV = MAU × OrderConv × Frequency × AOV tree.
                                       A Simpson MIX shift: promo penetration rises
                                       in one city because a high-promo cuisine grew
                                       its share — not because promos got deeper.
  make_foodtech_offtree() DEEP pack — the drop sits in NULL-city rows -> abstain.

Region / source names are fictional placeholders.
"""
from __future__ import annotations
import pandas as pd


def make_orders() -> pd.DataFrame:
    """GMV down ~12%, orders flat, AOV down — concentrated in Westland, and the
    cause is MIX (a promo flooded Westland with cheap orders), not a price cut."""
    rows = []

    def add(period, country, order_type, n, price, status="delivered", is_test=False):
        for _ in range(n):
            rows.append(dict(period=period, country=country, order_type=order_type,
                             gmv_usd=price, status=status, is_test=is_test))

    # period 0 (baseline)
    add("0", "Northland", "normal", 5000, 30)
    add("0", "Westland",  "normal", 6000, 30)
    add("0", "Eastland",  "normal", 4000, 12)
    add("0", "Westland", "normal", 50, 30, status="cancelled")   # base view must drop
    add("0", "Westland", "normal", 30, 999, is_test=True)        # base view must drop
    # period 1 (current): Westland flooded with cheap promo orders
    add("1", "Northland", "normal", 5000, 30)
    add("1", "Westland",  "normal", 4000, 30)
    add("1", "Westland",  "promo",  2200, 8)
    add("1", "Eastland",  "normal", 4000, 12)
    add("1", "Westland", "normal", 40, 30, status="cancelled")
    return pd.DataFrame(rows)


def make_visits() -> pd.DataFrame:
    """Acquisition pack: subscriptions = paywall_visits x paywall_conversion.
    Visits are flat; conversion falls 10%%->7%% inside BOTH sources equally. The
    cause is a real RATE drop, and it is NOT concentrated in one source — so the
    segment split finds no winner and the rate/mix split carries the story."""
    rows = []

    def add(period, mkt_source, n, converted):
        for _ in range(n):
            rows.append(dict(period=period, mkt_source=mkt_source, converted=converted))

    # period 0: each source 10000 visits @ 10% conversion -> 1000 subs each
    add("0", "search", 1000, 1); add("0", "search", 9000, 0)
    add("0", "social", 1000, 1); add("0", "social", 9000, 0)
    # period 1: visits flat, conversion 7% in BOTH -> 700 subs each
    add("1", "search", 700, 1);  add("1", "search", 9300, 0)
    add("1", "social", 700, 1);  add("1", "social", 9300, 0)
    return pd.DataFrame(rows)


def make_orders_unmapped() -> pd.DataFrame:
    """The entire GMV drop sits in rows whose `country` is NULL (an unmapped /
    newly-added segment the tree doesn't model). The country split silently
    excludes those rows and therefore CANNOT reconcile to the parent change —
    the engine abstains rather than blaming a country at random."""
    rows = []

    def add(period, country, n, price):
        for _ in range(n):
            rows.append(dict(period=period, country=country, order_type="normal",
                             gmv_usd=price, status="delivered", is_test=False))

    for period in ("0", "1"):
        add(period, "Northland", 5000, 30)
        add(period, "Westland",  5000, 30)
        add(period, "Eastland",  5000, 30)
    # the move lives entirely in NULL-country rows
    add("0", None, 3000, 30)     # 90,000
    add("1", None, 200, 30)      #  6,000  -> -84,000, invisible to a country split
    return pd.DataFrame(rows)


def make_foodtech_deep() -> pd.DataFrame:
    """DEEP pack, order-grain (1 row = 1 order). GMV falls ~3.9% with orders flat.

    The cause is a classic Simpson MIX shift, reachable only by walking the full
    GMV = MAU × OrderConv × Frequency × AOV identity down to a leaf:

      WHERE   the move localizes to city=Metro (Harbor is flat);
      FACTOR  within Metro, MAU/OrderConv/Frequency are flat -> AOV carries it;
      COMPOSE AOV = Food + Delivery + Service + Small − Discount; only Discount moved;
      FACTOR  Discount = PromoPenetration × AvgDiscount; AvgDiscount flat (8 always)
              -> PromoPenetration carries it (0.35 -> 0.50);
      RATE/MIX by cuisine: the within-cuisine promo rate NEVER changed (burgers 0.60,
              pizza 0.10 in both periods). Penetration rose purely because the order
              MIX shifted toward burgers (share 0.5 -> 0.8) — the high-promo cuisine.
              Promos did NOT get deeper or more frequent within any cuisine.

    Every step reconciles exactly, so the engine lands on the promo-penetration MIX
    leaf with HIGH confidence. Per-order economics are identical across the whole
    frame (food 25, delivery 3, service 1, small 0; promo orders carry an 8 discount),
    so nothing but the cuisine mix can move AOV — that is what makes it Simpson-clean.
    """
    rows = []
    counter = {"0": 0, "1": 0}   # per-period order counter (2 orders/user, disjoint by city)

    def add(period, city, cuisine, order_type, n):
        promo = order_type == "promo"
        gmv = 21 if promo else 29        # 25 + 3 + 1 + 0 − (8 if promo else 0)
        for i in range(n):
            idx = counter[period]
            counter[period] += 1
            user_idx = idx // 2          # two orders per user
            uid = f"{period}-u{user_idx}"
            c = user_idx % 10            # deterministic cohort split: 20% new, 10% resurr, 70% retained
            cohort_status = "new" if c < 2 else ("resurrected" if c == 2 else "retained")
            rows.append(dict(
                period=period, city=city, channel=("app" if i % 2 == 0 else "web"),
                cuisine=cuisine, order_type=order_type,
                signup_cohort=f"2025Q{(user_idx % 4) + 1}",
                gmv_usd=gmv, food_usd=25, delivery_fee_usd=3, service_fee_usd=1,
                small_order_fee_usd=0, discount_usd=(8 if promo else 0),
                items=3, is_paying_delivery=1, is_promo=(1 if promo else 0),
                user_id=uid,
                new_user_id=(uid if cohort_status == "new" else None),
                resurrected_user_id=(uid if cohort_status == "resurrected" else None),
                retained_user_id=(uid if cohort_status == "retained" else None),
                install_user_id=(uid if cohort_status == "new" else None),
                prev_active_user_id=(uid if cohort_status == "retained" else None),
            ))

    # period 0 — Metro: burgers 1000 (60% promo), pizza 1000 (10% promo); penetration 0.35
    add("0", "Metro", "burgers", "promo", 600); add("0", "Metro", "burgers", "normal", 400)
    add("0", "Metro", "pizza",   "promo", 100); add("0", "Metro", "pizza",   "normal", 900)
    add("0", "Harbor", "sushi",  "normal", 300)
    # period 1 — Metro: burger share 0.5 -> 0.8 (the MIX shift), within-cuisine promo unchanged;
    #            penetration 0.50, AOV 26.2 -> 25.0, orders held at 2000.
    add("1", "Metro", "burgers", "promo", 960); add("1", "Metro", "burgers", "normal", 640)
    add("1", "Metro", "pizza",   "promo",  40); add("1", "Metro", "pizza",   "normal", 360)
    add("1", "Harbor", "sushi",  "normal", 300)
    return pd.DataFrame(rows)


def make_foodtech_offtree() -> pd.DataFrame:
    """DEEP pack abstain scenario. The whole GMV drop sits in rows whose `city` is
    NULL (an unmapped segment the tree's WHERE axis can't see). The city split
    silently drops those rows via groupby(dropna) and therefore can't reconcile to
    the parent change — so the engine ABSTAINS instead of blaming Metro at random."""
    rows = []
    counter = {"0": 0, "1": 0}

    def add(period, city, n):
        for i in range(n):
            idx = counter[period]
            counter[period] += 1
            uid = f"{period}-u{idx // 2}"
            rows.append(dict(
                period=period, city=city, channel=("app" if i % 2 == 0 else "web"),
                cuisine="burgers", order_type="normal", signup_cohort="2025Q1",
                gmv_usd=29, food_usd=25, delivery_fee_usd=3, service_fee_usd=1,
                small_order_fee_usd=0, discount_usd=0, items=3, is_paying_delivery=1,
                is_promo=0, user_id=uid,
                new_user_id=None, resurrected_user_id=None, retained_user_id=uid,
                install_user_id=None, prev_active_user_id=uid,
            ))

    add("0", "Metro", 1000); add("1", "Metro", 1000)   # mapped city: flat
    add("0", None, 1000);    add("1", None, 200)        # NULL-city: −23,200, invisible to the split
    return pd.DataFrame(rows)


# --------------------------- RETENTION (rate/mix) ---------------------------
# User-period grain: 1 row = 1 active user in a period. retention_rate =
# retained_users / active_users (a RATIO). retained_users is a filtered count,
# expressed idiomatically as SUM(returned_flag) where returned_flag is 0/1.
_RET_DAY = {"0": "2026-05-04", "1": "2026-05-11"}
_RET_REGIONS = ("R1", "R2", "R3")
_RET_PARTNERS = ("rapid", "swift", "metro")


def make_retention_simpson() -> pd.DataFrame:
    """RETENTION pack, the killer case. Overall retention FALLS 62.5%% -> 59.25%%,
    yet EVERY cohort's own retention ROSE (organic 70->72, paid 45->47, referral
    60->61). The drop is pure MIX: acquisition tilted toward paid (share 0.20->0.40),
    the lowest-retention cohort, dragging the blended rate down while the product
    experience (within-cohort rate) actually improved.

    A naive aggregate ("retention is down, the product got worse") is WRONG. The
    reconciled rate/mix split proves it: rate effect +1.75pp, mix effect -5.0pp,
    summing exactly to the -3.25pp move — mix dominates, product is not at fault.
    Every cohort is balanced across region / delivery_partner (both inert here), so
    nothing but the cohort mix can move the blended rate."""
    rows = []
    counter = {"0": 0, "1": 0}

    def add(period, cohort, active, retained):
        for i in range(active):
            idx = counter[period]
            counter[period] += 1
            ret = i < retained
            rows.append(dict(
                period=period, day=_RET_DAY[period],
                user_id=f"{period}-{cohort}-{idx}", cohort=cohort,
                region=_RET_REGIONS[idx % 3], delivery_partner=_RET_PARTNERS[idx % 3],
                returned_next_period=bool(ret), returned_flag=int(ret),
            ))

    # baseline: 12,500 / 20,000 = 62.5%
    add("0", "organic", 11000, 7700)   # 70%, share 0.55
    add("0", "paid",     4000, 1800)   # 45%, share 0.20
    add("0", "referral", 5000, 3000)   # 60%, share 0.25
    # current: 11,850 / 20,000 = 59.25% — each cohort rate up, mix tilts to paid
    add("1", "organic",  7000, 5040)   # 72%, share 0.35
    add("1", "paid",     8000, 3760)   # 47%, share 0.40
    add("1", "referral", 5000, 3050)   # 61%, share 0.25
    return pd.DataFrame(rows)


def make_retention_offtree() -> pd.DataFrame:
    """RETENTION pack, the abstain case. Overall retention falls 61.5%% -> 58.0%%,
    but the cause lives OUTSIDE the tree: in cohort=NULL rows (region R1), the
    delivery_partner flipped rapid->slow and retention collapsed 70%% -> 35%%. The
    mapped cohorts are identical across periods (same shares, same rates), so the
    cohort rate/mix split reconciles to ~0 and CANNOT explain the -3.5pp move.

    Residual ~100%% -> the engine ABSTAINS rather than blaming a cohort at random.
    delivery_partner is present as a column but is NOT in the tree — the missing
    dimension the gate is there to catch."""
    rows = []
    counter = {"0": 0, "1": 0}

    def add(period, cohort, region, partner, active, retained):
        for i in range(active):
            idx = counter[period]
            counter[period] += 1
            ret = i < retained
            rows.append(dict(
                period=period, day=_RET_DAY[period], user_id=f"{period}-off-{idx}",
                cohort=cohort, region=region, delivery_partner=partner,
                returned_next_period=bool(ret), returned_flag=int(ret),
            ))

    for period in ("0", "1"):
        # mapped cohorts: identical shares AND rates both periods -> rate/mix ~ 0
        add(period, "organic",  "R2", "swift", 10000, 6500)   # 65%
        add(period, "paid",     "R2", "swift",  4000, 2000)   # 50%
        add(period, "referral", "R3", "metro",  4000, 2400)   # 60%
    # the entire move sits in cohort=NULL rows: a delivery_partner shift in R1
    add("0", None, "R1", "rapid", 2000, 1400)   # 70%
    add("1", None, "R1", "slow",  2000,  700)   # 35%  -> invisible to a cohort split
    return pd.DataFrame(rows)


def make_retention_unexplained() -> pd.DataFrame:
    """RETENTION pack, the 'unexplained + trap' abstain case. Overall retention
    falls 62%% -> 56%%, but the cause is an EXTERNAL event (say a competitor's
    market-wide promo) that NO column represents. Mechanically:

      * the mapped cohorts (organic/paid/referral) are FLAT both weeks — same
        shares, same rates — so the cohort rate/mix split reconciles to ~0;
      * the whole drop sits in cohort=NULL rows (users whose acquisition source is
        untracked), spread evenly across region, so no axis in the tree localizes it.
        The rate/mix split therefore leaves ~100%% of the move unexplained -> ABSTAIN.

    The TRAP: signup_source_v2 is a new tracking flag that switched on in the current
    week for 60%% of rows, assigned INDEPENDENTLY of whether a user returned. It is
    NOT causal — within the current week, retention is identical for flag-on and
    flag-off — but because it correlates with the period, a naive cross-period
    groupby shows flag-on users retaining worse. An LLM reading the raw data is
    likely to name the tracking change as 'the cause'. It is a plausible lie; the
    engine refuses to be seduced and abstains instead. Tens of thousands of rows."""
    rows = []
    counter = {"0": 0, "1": 0}

    def add(period, cohort, active, retained):
        for i in range(active):
            idx = counter[period]
            counter[period] += 1
            ret = i < retained
            # 60% rollout in the CURRENT week only, keyed on i (NOT on `ret`) so the
            # flag is uncorrelated with returning -> non-causal within the period.
            v2 = (period == "1") and (i % 5 < 3)
            rows.append(dict(
                period=period, day=_RET_DAY[period],
                user_id=f"{period}-unx-{idx}", cohort=cohort,
                region=_RET_REGIONS[idx % 3], delivery_partner=_RET_PARTNERS[idx % 3],
                signup_source_v2=bool(v2),
                returned_next_period=bool(ret), returned_flag=int(ret),
            ))

    for period in ("0", "1"):
        # mapped cohorts: FLAT both weeks (shares + rates stable) -> rate/mix ~ 0
        add(period, "organic",  10000, 7000)   # 70%
        add(period, "paid",      6000, 2700)   # 45%
        add(period, "referral",  8000, 4800)   # 60%
    # untracked cohort (NULL): carries the ENTIRE drop, spread across region.
    # overall 62% -> 56%; the cohort axis cannot see it -> the engine ABSTAINS.
    add("0", None, 16000, 10300)   # 64.375%
    add("1", None, 16000,  7900)   # 49.375%
    return pd.DataFrame(rows)


def make_retention_external() -> pd.DataFrame:
    """RETENTION pack, the HONEST abstain case. Overall retention falls 62%% -> 56%%,
    and the drop is EQUALLY PRESENT in every dimension the data has:

      * within every cohort, retention falls by the same ~6pp (organic 70->64,
        paid 45->39, referral 60->54);
      * within every region, the same uniform ~6pp fall;
      * the cohort mix is unchanged (shares stable), and there are NO NULL/unmapped
        rows and NO special groups.

    So the rate/mix split reconciles EXACTLY (rate effect = the whole -6pp move, mix
    effect ~ 0), but the rate effect is spread evenly across every cohort — no cohort
    concentrates it. The true cause is an EXTERNAL event (a competitor, a season)
    that is represented by NO column at all and hits everyone alike. Because nothing
    in the data localizes it, the engine ABSTAINS (diffuse abstain) rather than
    confidently blaming 'the product' — which is what a naive within-cohort read,
    seeing every cohort down, would conclude.

    Cohort weights organic/paid/referral = 0.5/0.2/0.3 give the clean 62% -> 56%."""
    rows = []
    counter = {"0": 0, "1": 0}

    def add(period, cohort, active, retained):
        for i in range(active):
            idx = counter[period]
            counter[period] += 1
            ret = i < retained
            rows.append(dict(
                period=period, day=_RET_DAY[period],
                user_id=f"{period}-ext-{idx}", cohort=cohort,
                region=_RET_REGIONS[idx % 3], delivery_partner=_RET_PARTNERS[idx % 3],
                returned_next_period=bool(ret), returned_flag=int(ret),
            ))

    # baseline: 12,400 / 20,000 = 62.0%   (each cohort at its baseline rate)
    add("0", "organic",  10000, 7000)   # 70%, share 0.50
    add("0", "paid",      4000, 1800)   # 45%, share 0.20
    add("0", "referral",  6000, 3600)   # 60%, share 0.30
    # current: 11,200 / 20,000 = 56.0%   (same shares, EVERY cohort down a uniform 6pp)
    add("1", "organic",  10000, 6400)   # 64%, share 0.50
    add("1", "paid",      4000, 1560)   # 39%, share 0.20
    add("1", "referral",  6000, 3240)   # 54%, share 0.30
    return pd.DataFrame(rows)
