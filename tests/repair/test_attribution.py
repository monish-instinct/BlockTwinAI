"""M5 attribution: earliest violation, causal scores and the rho/budget mask."""

from __future__ import annotations

import numpy as np
import pytest

from tests.repair.helpers import LATE_QUOTA_STEPS
from veritwin.repair.attribution import (
    METHODS,
    attribute,
    blocked_entries,
    build_mask,
    earliest_violation,
    hold_baseline,
)
from veritwin.schema import D_U, A, X

START_MID = 20


def test_earliest_violation_none_on_feasible_plan(twin, good_u, x0, ctx, day) -> None:
    res = twin.predict(good_u[None], x0, ctx, day)
    assert bool(res.feasible()[0])
    assert earliest_violation(res) is None


def test_earliest_violation_finds_tank_floor(twin, bad_u, x0, ctx, day) -> None:
    res = twin.predict(bad_u[None], x0, ctx, day)
    ev = earliest_violation(res)
    assert ev is not None
    t_star, k = ev
    assert res.constraint_names[k] == "tes_soc_min"
    g = res.margins[0].numpy()
    act = res.active
    assert g[t_star, k] > 0
    # no active violation anywhere before t*
    assert not ((g[:t_star] > 0) & act[:t_star]).any()
    # the tank empties only after the under-production starts (10:00, step 40)
    assert 40 <= t_star < 60


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("start", [0, START_MID])
def test_scores_causal_and_mask_contract(method, start, twin, bad_u, x0, ctx, day) -> None:
    full = twin.predict(bad_u[None], x0, ctx, day)
    x_start = full.states[0, start].numpy()
    rho, budget = 0.8, 24
    att = attribute(twin, bad_u, x_start, ctx, day, start=start, method=method, rho=rho,
                    budget=budget)
    assert att.t_star is not None and att.constraint == "tes_soc_min"
    T = bad_u.shape[0]
    assert att.scores.shape == (T, D_U) and att.mask.shape == (T, D_U)
    assert (att.scores >= 0).all()
    # causality: exactly zero after t* and before start
    assert (att.scores[att.t_star + 1:] == 0).all()
    assert (att.scores[:start] == 0).all()
    assert att.scores.sum() > 0
    # mask: at most budget entries, only where scores are positive, inside [start, t*]
    n = att.n_entries
    assert 1 <= n <= budget
    assert not att.fallback
    assert (att.scores[att.mask] > 0).all()
    rows = np.nonzero(att.mask)[0]
    assert rows.min() >= start and rows.max() <= att.t_star
    np.testing.assert_array_equal(att.steps, np.unique(rows))
    # share rho reached unless the budget capped the mask
    share = att.scores[att.mask].sum() / att.scores.sum()
    assert share == pytest.approx(att.share)
    assert share >= rho - 1e-9 or n == budget
    # top-score set: every masked score >= every unmasked score
    assert att.scores[att.mask].min() >= att.scores[~att.mask].max() - 1e-15


def test_grad_attribution_points_at_chiller_command(twin, bad_u, x0, ctx, day) -> None:
    att = attribute(twin, bad_u, x0, ctx, day, method="grad")
    # tank floor is driven by chiller output vs load: q_ch and run fractions carry the score
    per_action = att.scores.sum(axis=0)
    assert per_action[A["q_ch_kw"]] > 0
    assert per_action[A["p_bat_kw"]] == 0  # the battery does not touch the tank
    # one rollout with a backward pass: honest step evals
    assert att.step_evals == bad_u.shape[0]


def test_feasible_plan_gives_empty_attribution(twin, good_u, x0, ctx, day) -> None:
    att = attribute(twin, good_u, x0, ctx, day, method="grad")
    assert att.t_star is None and att.n_entries == 0 and att.steps.size == 0


def test_build_mask_smallest_set_with_share_rho() -> None:
    T = 10
    scores = np.zeros((T, D_U))
    scores[8, 0], scores[7, 0], scores[6, 1], scores[2, 3] = 5.0, 3.0, 1.5, 0.5  # total 10
    mask, share, fb = build_mask(scores, rho=0.8, budget=24, t_star=8, start=0)
    assert not fb
    # 5 + 3 = 8 = 0.8 of the total: exactly the two top entries
    assert mask.sum() == 2 and mask[8, 0] and mask[7, 0]
    assert share == pytest.approx(0.8)
    mask, share, _ = build_mask(scores, rho=0.81, budget=24, t_star=8, start=0)
    assert mask.sum() == 3 and mask[6, 1]
    # budget caps the mask even when rho is not reached
    mask, share, _ = build_mask(scores, rho=1.0, budget=2, t_star=8, start=0)
    assert mask.sum() == 2 and share == pytest.approx(0.8)


def test_build_mask_fallback_when_all_scores_zero() -> None:
    scores = np.zeros((10, D_U))
    mask, share, fb = build_mask(scores, rho=0.8, budget=8, t_star=5, start=3)
    assert fb and share == 0.0
    assert mask.sum() == 8
    rows = np.nonzero(mask)[0]
    assert rows.min() >= 3 and rows.max() <= 5


def test_hold_baseline_holds_state(twin, bad_u, x0, ctx, day) -> None:
    ub = hold_baseline(twin, bad_u, ctx, 0)
    res = twin.predict(ub[None], x0, ctx, day)
    soc = res.states[0, :, X["tes_soc"]].numpy()
    assert np.abs(soc - soc[0]).max() < 0.02
    assert np.allclose(res.states[0, :, X["prod_m1"]].numpy(), 0.0)
    np.testing.assert_allclose(res.states[0, :, X["bat_soc"]].numpy(), x0[X["bat_soc"]])


def test_random_attribution_ablation(twin, bad_u, x0, ctx, day) -> None:
    """X6 'attribution randomised': seeded random mask over [start, t*], same budget."""
    start, budget = START_MID, 24
    full = twin.predict(bad_u[None], x0, ctx, day)
    x_start = full.states[0, start].numpy()
    shared = twin.predict(bad_u[None], None, ctx, day, start=start, x_start=x_start)
    real = attribute(twin, bad_u, x_start, ctx, day, start=start, method="grad", budget=budget)
    a = attribute(twin, bad_u, x_start, ctx, day, start=start, method="random", budget=budget,
                  result=shared, seed=11)
    b = attribute(twin, bad_u, x_start, ctx, day, start=start, method="random", budget=budget,
                  result=shared, seed=11)
    c = attribute(twin, bad_u, x_start, ctx, day, start=start, method="random", budget=budget,
                  result=shared, seed=12)
    assert a.t_star == real.t_star and a.constraint == real.constraint
    assert a.step_evals == 0                      # t* came from the shared rating
    np.testing.assert_array_equal(a.mask, b.mask)  # reproducible
    assert not np.array_equal(a.mask, c.mask)      # and seed-dependent
    rows = np.nonzero(a.mask)[0]
    assert rows.min() >= start and rows.max() <= a.t_star
    assert a.n_entries == budget and not a.fallback
    # without a shared rating it pays exactly one rollout from start
    d = attribute(twin, bad_u, x_start, ctx, day, start=start, method="random", budget=budget)
    assert d.step_evals == bad_u.shape[0] - start


def test_blocked_entries_rule() -> None:
    u = np.array([[1.0, 0.0, 0.5, 0.2]])
    lo = np.array([[0.0, 0.0, 0.0, 0.2]])
    hi = np.array([[1.0, 1.0, 1.0, 0.2]])
    rng = np.ones(4)
    slope = np.array([[-1.0, 1.0, -1.0, -1.0]])   # helpful: up, down, up, up
    b = blocked_entries(u, lo, hi, slope, rng)
    # at hi needing up, at lo needing down, free, point box
    np.testing.assert_array_equal(b, [[True, True, False, True]])
    # opposite direction frees the bound entries, the point box stays blocked
    np.testing.assert_array_equal(blocked_entries(u, lo, hi, -slope, rng),
                                  [[False, False, False, True]])
    np.testing.assert_array_equal(blocked_entries(u, lo, hi, None, rng),
                                  [[False, False, False, True]])


@pytest.mark.parametrize("method", ["grad", "ig", "counterfactual"])
def test_mask_skips_entries_pinned_at_their_bound(method, twin, late_u, x0, ctx, day) -> None:
    """Regression: a missed quota used to be attributed to run entries already at 1.0."""
    att = attribute(twin, late_u, x0, ctx, day, method=method)
    assert att.constraint == "production_quota"
    lo, hi = twin.constraints_for(day, late_u.shape[0]).action_bounds()
    t, a = np.nonzero(att.mask)
    assert len(t) > 0
    run = A["run_m3"]
    pinned = (a == run) & (late_u[t, a] >= hi[t, a] - 1e-9)
    # scored entries never include a pinned one; the step-back fallback (counterfactual here:
    # its only nonzero score is the pinned 0 -> 1 switch at step 50) has no direction to check
    assert att.fallback or not pinned.any()
    # m3 run entries at 1.0 (raising them is the helpful direction) score exactly zero
    assert (att.scores[LATE_QUOTA_STEPS, run] == 0.0).all()
    assert not (np.asarray(hi)[t, a] - np.asarray(lo)[t, a] <= 1e-9).any()
    if method == "grad":
        assert att.meta["n_blocked"] > 0
        raw = attribute(twin, late_u, x0, ctx, day, method=method, respect_bounds=False)
        tr, ar = np.nonzero(raw.mask)
        # the unfiltered mask is exactly the stalled one: m3 at 1.0 right before the deadline
        assert (ar == run).all() and (late_u[tr, ar] == 1.0).all()


def test_out_of_box_entries_never_blocked() -> None:
    """A point box [0, 0] blocks only an entry inside it; an entry outside any box (either
    side, any slope) is never blocked because projecting it onto the box is always possible."""
    u = np.array([[0.0, 1e-3, 1.2, -0.1]])
    lo = np.array([[0.0, 0.0, 0.0, 0.0]])
    hi = np.array([[0.0, 0.0, 1.0, 1.0]])
    rng = np.ones(4)
    for slope in (None, np.array([[-1.0, -1.0, -1.0, 1.0]]), np.array([[1.0, 1.0, 1.0, -1.0]])):
        np.testing.assert_array_equal(blocked_entries(u, lo, hi, slope, rng),
                                      [[True, False, False, False]])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("machines", [("m2",), ("m2", "m3")])
def test_out_of_window_run_in_mask(method, machines, twin, good_u, x0, ctx, day) -> None:
    from tests.repair.helpers import out_of_window_plan

    _, hi = twin.constraints_for(day, good_u.shape[0]).action_bounds()
    u, step = out_of_window_plan(good_u, hi, machines)
    att = attribute(twin, u, x0, ctx, day, method=method)
    assert att.t_star == step and att.constraint == "machine_window"
    assert att.meta["n_out_of_box"] == len(machines)
    for m in machines:
        assert att.scores[step, A[f"run_{m}"]] > 0
        if method != "random":  # the ablation's mask is a random subset by design
            assert att.mask[step, A[f"run_{m}"]]
