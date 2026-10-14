"""B3 GA planner over the twin: bounded plans, improving fitness, reproducible."""

from __future__ import annotations

import numpy as np
import pytest

from veritwin.baselines.ga import GaPlanner
from veritwin.context.scenarios import make_day
from veritwin.interfaces import Controller
from veritwin.schema import D_U, MACHINE_IDS, A, DayContext
from veritwin.spec import PlantSpec, load_spec
from veritwin.twin.model import TwinModel, initial_state


@pytest.fixture(scope="module")
def spec() -> PlantSpec:
    return load_spec()


@pytest.fixture(scope="module")
def day(spec: PlantSpec) -> DayContext:
    return make_day(spec, "2025-05-01", seed=1)


@pytest.fixture(scope="module")
def twin(spec: PlantSpec) -> TwinModel:
    return TwinModel(spec)


def _check_bounds(spec: PlantSpec, day: DayContext, u: np.ndarray, start: int) -> None:
    T = spec.time.horizon_steps
    assert u.shape == (T - start, D_U)
    assert np.isfinite(u).all()
    ch, bat = spec.chillers, spec.battery
    q = u[:, A["q_ch_kw"]]
    assert (q >= 0).all() and (q <= ch.total_capacity_kw_th + 1e-9).all()
    t = u[:, A["t_chws_c"]]
    assert (t >= ch.t_chws_min_c - 1e-9).all() and (t <= ch.t_chws_max_c + 1e-9).all()
    assert (np.abs(u[:, A["p_bat_kw"]]) <= bat.p_max_kw + 1e-9).all()
    for m in MACHINE_IDS:
        r = u[:, A[f"run_{m}"]]
        assert (r >= 0).all() and (r <= 1).all()
        allowed = np.asarray(day.allowed_steps[m], dtype=bool)[start:]
        assert (r[~allowed] == 0).all()


@pytest.mark.parametrize("start", [0, 40])
def test_ga_plan_within_bounds_and_improves(spec, day, twin, start) -> None:
    x0 = initial_state(spec)
    ga = GaPlanner(spec, twin, pop=24, generations=12, seed=7, seed_rule_based=False)
    assert isinstance(ga, Controller)
    u = ga.plan(day, x0, start)
    _check_bounds(spec, day, u, start)
    h = np.asarray(ga.history)
    assert len(h) == 12
    assert (np.diff(h) <= 1e-9).all()       # elitist: best fitness never gets worse
    assert h[-1] < h[0]                      # and it improves over the generations
    assert ga.last_stats["best_fitness_inr"] == pytest.approx(h[-1])
    if ga.last_stats["fallback"] == "none":
        assert ga.last_fitness == pytest.approx(h[-1])
    assert ga.last_stats["step_evals"] > 0


def test_ga_seeded_with_rule_based_and_reproducible(spec, day, twin) -> None:
    x0 = initial_state(spec)
    a = GaPlanner(spec, twin, pop=16, generations=5, seed=3)
    b = GaPlanner(spec, twin, pop=16, generations=5, seed=3)
    ua, ub = a.plan(day, x0), b.plan(day, x0)
    np.testing.assert_array_equal(ua, ub)
    _check_bounds(spec, day, ua, 0)
    # seeding with today's practice beats a purely random start of the same size
    r = GaPlanner(spec, twin, pop=16, generations=5, seed=3, seed_rule_based=False)
    r.plan(day, x0)
    assert a.history[-1] < r.history[-1]


def test_expand_coarsen_roundtrip(spec, day, twin) -> None:
    ga = GaPlanner(spec, twin, pop=4, generations=1)
    start = 6  # mid-hour start: first block is partial
    H = ga.n_hours(start)
    assert H == 24 - start // 4
    rng = np.random.default_rng(0)
    genes = rng.random(H * D_U)
    u = ga.expand(genes[None], day, start)[0]
    assert (u[:start] == 0).all()
    back = ga.coarsen(u[start:], start)
    # blocks fully inside the allowed windows come back exactly
    full = ga.expand(back[None], day, start)[0]
    np.testing.assert_allclose(full, u, atol=1e-12)


@pytest.mark.parametrize(("date", "seed"), [("2025-01-15", 3), ("2025-05-01", 1),
                                            ("2025-08-10", 2)])
def test_ga_default_plan_is_feasible(spec, twin, date, seed) -> None:
    """Regression: at the default penalty a hair-short production quota used to win."""
    day = make_day(spec, date, seed=seed)
    x0 = initial_state(spec)
    ga = GaPlanner(spec, twin, pop=64, generations=60, seed=0)
    u = ga.plan(day, x0)
    _check_bounds(spec, day, u, 0)
    assert ga.last_stats["feasible"]
    assert ga.last_stats["ga_feasible"]          # the GA itself, not the fallback
    assert ga.last_stats["fallback"] == "none"
    full = np.zeros((spec.time.horizon_steps, D_U))
    full[:] = u
    r = twin.predict(full[None], None, day.context_array("frame"), day, start=0, x_start=x0)
    assert bool(r.feasible()[0])


def test_ga_fitness_ranks_feasible_first(spec, day, twin) -> None:
    """Any infeasible plan scores worse than any feasible one (Deb's rule in scalar form)."""
    from veritwin.baselines.rule_based import RuleBasedController

    x0 = initial_state(spec)
    ga = GaPlanner(spec, twin, pop=4, generations=1)
    ok = np.asarray(RuleBasedController(spec).plan(day, x0, 0), dtype=np.float64)
    bad = ok.copy()
    for m in MACHINE_IDS:
        bad[:, A[f"run_{m}"]] = 0.0              # no production: misses the quota, but cheap
    fit, res = ga.fitness(np.stack([ok, bad]), day, x0, 0, day.context_array("frame"))
    feas = res.feasible().cpu().numpy()
    assert feas[0] and not feas[1]
    assert float(res.total_cost[1]) < float(res.total_cost[0])
    assert fit[1] > fit[0] + 0.5 * ga.infeasible_inr


def test_ga_falls_back_to_rule_based_when_infeasible(spec, day, twin) -> None:
    x0 = initial_state(spec)
    # a hopeless GA: random start, one generation, no rule-based seed; fallback is opt-in
    ga = GaPlanner(spec, twin, pop=4, generations=1, seed=0, seed_rule_based=False,
                   fallback_rule_based=True)
    u = ga.plan(day, x0)
    if ga.last_stats["ga_feasible"]:
        pytest.skip("random GA happened to be feasible")
    assert ga.last_stats["fallback"] == "rule_based"
    assert ga.last_stats["feasible"]
    from veritwin.baselines.rule_based import RuleBasedController

    np.testing.assert_allclose(u, RuleBasedController(spec).plan(day, x0, 0))
    off = GaPlanner(spec, twin, pop=4, generations=1, seed=0, seed_rule_based=False,
                    fallback_rule_based=False)
    off.plan(day, x0)
    assert off.last_stats["fallback"] == "none" and not off.last_stats["feasible"]


def test_ga_default_never_substitutes_rule_based_plan(spec, day, twin) -> None:
    """Regression: B3 must report the GA's own plan, not silently B1's, when it is infeasible."""
    x0 = initial_state(spec)
    ga = GaPlanner(spec, twin, pop=4, generations=1, seed=0, seed_rule_based=False)
    assert ga.fallback_rule_based is False
    u = ga.plan(day, x0)
    st = ga.last_stats
    assert st["fallback"] == "none"
    assert st["feasible"] == st["ga_feasible"]
    assert st["seeded_rule_based"] is False and st["seed_fitness_inr"] is None
    assert st["improved_on_seed"] is None
    full = np.zeros((spec.time.horizon_steps, D_U))
    full[:] = u
    r = twin.predict(full[None], None, day.context_array("frame"), day, start=0, x_start=x0)
    assert bool(r.feasible()[0]) == st["ga_feasible"]
    assert float(r.total_cost[0]) == pytest.approx(st["total_cost_inr"])


def test_ga_reports_rule_based_seed(spec, day, twin) -> None:
    x0 = initial_state(spec)
    ga = GaPlanner(spec, twin, pop=8, generations=3, seed=1)
    ga.plan(day, x0)
    st = ga.last_stats
    assert st["seeded_rule_based"] is True
    assert st["seed_fitness_inr"] is not None
    # elitist GA: its best is never worse than the seed it started from
    assert st["best_fitness_inr"] <= st["seed_fitness_inr"] + 1e-6
    assert st["improved_on_seed"] == (st["best_fitness_inr"] < st["seed_fitness_inr"])
