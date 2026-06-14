"""The YAML packs are REAL, not decorative: they parse into the same objects the
engine walks, both packs run, and the Python constants don't drift from YAML."""
import re

from inferah_engine import (investigate, SyntheticSource, render, narrate,
                            GMV_TREE, GMV_MEASURES)
from inferah_engine.loader import load_pack
from inferah_engine.synthetic import (make_orders, make_visits,
                                      make_foodtech_deep, make_foodtech_offtree,
                                      make_retention_simpson, make_retention_offtree,
                                      make_retention_unexplained, make_retention_external)


def _flatten(node):
    yield (node.id, node.measure, node.relation, tuple(node.segment_dims))
    for c in node.children:
        yield from _flatten(c)


def test_gmv_yaml_matches_python_constants():
    pack = load_pack("trees/gmv_drop.yaml")
    assert list(_flatten(pack.tree)) == list(_flatten(GMV_TREE))
    assert {k: (m.kind, m.column, m.numerator, m.denominator)
            for k, m in pack.measures.items()} == \
           {k: (m.kind, m.column, m.numerator, m.denominator)
            for k, m in GMV_MEASURES.items()}


def test_gmv_pack_runs_from_yaml():
    pack = load_pack("trees/gmv_drop.yaml")
    res = investigate(SyntheticSource(make_orders(), pack.measures), pack.tree)
    assert res.significant and not res.abstained


def test_acquisition_pack_runs_and_finds_rate():
    pack = load_pack("trees/acquisition.yaml")
    res = investigate(SyntheticSource(make_visits(), pack.measures), pack.tree)
    assert res.significant and not res.abstained
    # subscriptions fell via a conversion RATE drop, not localizable to one source
    assert not any(s.winner_share >= 0.55 for s in res.steps if s.kind == "segment")
    mix = next(s for s in res.steps if s.kind == "mix")
    assert mix.winner == "conv_rate"


def test_deep_pack_loads_and_exercises_every_node_type():
    """The deep pack uses all four primitives — factor (LMDI), segment (WHERE),
    signed compose (AOV = Σ ±term), and rate/mix. Loading it proves the loader
    parses summand `sign: -1` and count-distinct measures."""
    pack = load_pack("trees/gmv_foodtech_deep.yaml")
    assert pack.measures["mau"].kind == "count" and pack.measures["mau"].distinct
    assert pack.measures["mau"].extensive is False        # distinct user count is intensive
    assert pack.measures["orders"].extensive is True
    # the discount summand carries a negative sign in the AOV composition
    aov = next(c for c in pack.tree.children if c.id == "aov")
    discount = next(c for c in aov.children if c.id == "discount")
    assert discount.relation == "summand" and discount.sign == -1


def test_deep_pack_reaches_promo_mix_leaf_and_reconciles():
    """GMV falls via a Simpson MIX shift; the engine walks WHERE→FACTOR→COMPOSE→
    FACTOR→RATE/MIX and lands on promo-penetration MIX, reconciling at every step."""
    pack = load_pack("trees/gmv_foodtech_deep.yaml")
    res = investigate(SyntheticSource(make_foodtech_deep(), pack.measures), pack.tree)
    assert res.significant and not res.abstained
    assert res.confidence == "high"
    # localized to Metro on the WHERE axis
    where = next(s for s in res.steps if s.kind == "segment" and s.winner_share >= 0.55)
    assert where.winner == "Metro"
    # AOV carried it (a factor step), the signed compose blamed discount,
    compose = next(s for s in res.steps if s.kind == "compose")
    assert compose.winner == "discount"
    # and the final leaf is the MIX side of promo penetration, not the rate side
    mix = res.steps[-1]
    assert mix.kind == "mix" and mix.winner == "promo_mix"
    assert all(s.recon.ok for s in res.steps)


def test_deep_pack_abstains_on_null_city_rows():
    """The whole drop sits in NULL-city rows the WHERE axis can't see → the city
    split can't reconcile and the engine abstains instead of blaming Metro."""
    pack = load_pack("trees/gmv_foodtech_deep.yaml")
    res = investigate(SyntheticSource(make_foodtech_offtree(), pack.measures), pack.tree)
    assert res.significant and res.abstained
    assert "city" in res.unreconciled


def test_retention_pack_reaches_mix_leaf_despite_every_cohort_improving():
    """The killer case: overall retention FALLS yet every cohort's own rate rose.
    A naive aggregate says the product got worse; the reconciled rate/mix split
    proves the cause is MIX (acquisition tilted to a low-retention cohort), and
    the rate effect is positive — the product is not at fault."""
    pack = load_pack("trees/retention.yaml")
    src = SyntheticSource(make_retention_simpson(), pack.measures)
    # the aggregate an LLM would see: retention is down
    assert src.aggregate("1", "retention_rate") < src.aggregate("0", "retention_rate")
    res = investigate(src, pack.tree)
    assert res.significant and not res.abstained
    assert res.confidence == "high"
    mix = res.steps[-1]
    assert mix.kind == "mix" and mix.winner == "retention_mix_effect"
    # mix is the negative driver; the rate effect is POSITIVE (cohorts improved)
    assert mix.parts["retention_mix_effect"] < 0 < mix.parts["retention_rate_effect"]
    assert all(s.recon.ok for s in res.steps)


def test_retention_pack_abstains_when_drop_is_off_tree():
    """Generalized abstain on the RATE/MIX axis: the drop lives in cohort=NULL rows
    (a delivery_partner shift the tree doesn't model). The cohort rate/mix split
    reconciles to ~0 and can't explain the move → the engine abstains, naming the
    unmodelled dimension instead of blaming a cohort at random."""
    pack = load_pack("trees/retention.yaml")
    res = investigate(SyntheticSource(make_retention_offtree(), pack.measures), pack.tree)
    assert res.significant and res.abstained
    assert "cohort" in res.unreconciled
    # the abstain came from the rate/mix step, which failed to reconcile
    assert res.steps[-1].kind == "mix" and not res.steps[-1].recon.ok


def test_retention_abstains_on_unexplained_external_cause():
    """The unexplained case: retention drops 62%->56% but the cause is an external
    event no column represents. The mapped cohorts are flat and the move sits in
    cohort=NULL rows, so the cohort rate/mix split leaves ~100% unexplained → the
    engine ABSTAINS rather than blaming a cohort."""
    pack = load_pack("trees/retention.yaml")
    df = make_retention_unexplained()
    res = investigate(SyntheticSource(df, pack.measures), pack.tree)
    assert res.significant and res.abstained
    assert "cohort" in res.unreconciled
    # the cohort axis explains essentially none of the move
    assert res.steps[-1].kind == "mix" and res.steps[-1].recon.residual_pct > 90
    # the mapped cohorts did NOT move — the drop is genuinely off the tree
    mapped = df[df.cohort.notna()]
    by = mapped.groupby(["cohort", "period"]).returned_flag.mean().unstack()
    assert ((by["0"] - by["1"]).abs() < 1e-9).all()


def _numbers(text):
    """Every numeric token in a string, normalized (unicode minus -> ascii, 2dp)."""
    text = text.replace("−", "-").replace(",", "")
    return [round(float(x), 2) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]


def test_narrate_invents_no_numbers_absent_from_render():
    """narrate() may PHRASE but never COMPUTE: every number it prints must already
    appear in the engine's verified render() output. This would have caught the bug
    where narrate emitted a concentration % (winner_share) that render never showed."""
    cases = [
        ("trees/gmv_drop.yaml", make_orders(), "GMV"),
        ("trees/gmv_foodtech_deep.yaml", make_foodtech_deep(), "GMV"),       # segment winner
        ("trees/acquisition.yaml", make_visits(), "Subscriptions"),          # rate winner
        ("trees/retention.yaml", make_retention_simpson(), "Retention"),     # mix winner
        ("trees/retention.yaml", make_retention_external(), "Retention"),    # diffuse abstain
        ("trees/retention.yaml", make_retention_offtree(), "Retention"),     # residual abstain
    ]
    for path, df, label in cases:
        pack = load_pack(path)
        res = investigate(SyntheticSource(df, pack.measures), pack.tree)
        rendered = _numbers(render(res, metric_label=label))
        for n in _numbers(narrate(res, metric_label=label)):
            assert any(abs(n - r) <= 0.05 for r in rendered), (
                f"{label}: narrate() emitted {n}, absent from render():\n"
                f"{render(res, metric_label=label)}")


def test_retention_abstains_on_uniform_external_drop():
    """The HONEST abstain: retention falls a uniform ~6pp inside EVERY cohort and
    EVERY region with mix unchanged. The rate/mix split reconciles exactly (no
    residual), but the rate effect is spread evenly — no segment concentrates it —
    so the cause is off the tree (an external event). The engine abstains instead of
    confidently blaming 'the product', which a naive within-cohort read would do."""
    pack = load_pack("trees/retention.yaml")
    df = make_retention_external()
    # naive within-cohort read: every cohort is DOWN ~6pp -> "the product got worse"
    by = df.groupby(["cohort", "period"]).returned_flag.mean().unstack()
    assert ((by["0"] - by["1"]).round(4) == 0.06).all()
    # ...and every region is equally, uniformly down -> no axis localizes it
    byr = df.groupby(["region", "period"]).returned_flag.mean().unstack()
    assert ((byr["0"] - byr["1"]) - 0.06).abs().max() < 0.001

    res = investigate(SyntheticSource(df, pack.measures), pack.tree)
    assert res.significant and res.abstained
    last = res.steps[-1]
    # it RECONCILES (residual ~0) yet abstains because the move is diffuse
    assert last.kind == "mix" and last.recon.ok and last.winner == "retention_rate_effect"
    assert "spread evenly" in res.unreconciled and "cohort" in res.unreconciled


def test_diffuse_abstain_is_pack_opt_in_not_hardcoded():
    """Proof the diffuse abstain is a PACK POLICY, not a property baked into the math:
    the identical uniform-drop shape abstains only when the rate node opts in. Flip
    the flag off and the engine reports the rate effect; the acquisition pack (same
    uniform shape, no opt-in) is unaffected and still localizes to conv_rate."""
    pack = load_pack("trees/retention.yaml")
    df = make_retention_external()
    assert investigate(SyntheticSource(df, pack.measures), pack.tree).abstained

    rate = next(c for c in pack.tree.children if c.relation == "rate")
    rate.abstain_if_diffuse = False
    res = investigate(SyntheticSource(df, pack.measures), pack.tree)
    assert not res.abstained and res.steps[-1].winner == "retention_rate_effect"

    acq = load_pack("trees/acquisition.yaml")
    r2 = investigate(SyntheticSource(make_visits(), acq.measures), acq.tree)
    assert not r2.abstained
    assert next(s for s in r2.steps if s.kind == "mix").winner == "conv_rate"


def test_unexplained_trap_flag_is_correlated_but_not_causal():
    """signup_source_v2 is the LLM trap: it correlates with the period (a naive
    cross-period groupby makes flag-on look worse) yet is NOT causal — within the
    current week, flag-on and flag-off retention are identical."""
    df = make_retention_unexplained()
    # correlated with period: off in baseline, ~60% on in current
    share = df.groupby("period").signup_source_v2.mean()
    assert share["0"] == 0.0 and abs(share["1"] - 0.60) < 0.01
    # cross-period groupby makes the flag look harmful (the seductive lie)
    by_flag = df.groupby("signup_source_v2").returned_flag.mean()
    assert by_flag[True] < by_flag[False] - 0.03
    # but within the current week, flag-on == flag-off -> non-causal
    cur = df[df.period == "1"]
    by_flag_cur = cur.groupby("signup_source_v2").returned_flag.mean()
    assert abs(by_flag_cur[True] - by_flag_cur[False]) < 1e-9
