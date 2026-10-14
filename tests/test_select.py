"""M8 plan selection: feasible first, lowest cost, ties by largest slack."""

from __future__ import annotations

import numpy as np
import pytest

from tests.repair.helpers import base_plan, over_discharge
from veritwin.context.scenarios import make_day
from veritwin.schema import A, DayContext
from veritwin.select import select_plan
from veritwin.spec import PlantSpec, load_spec
from veritwin.twin.model import RolloutResult, TwinModel, initial_state


@pytest.fixture(scope="module")
def spec() -> PlantSpec:
    return load_spec()


@pytest.fixture(scope="module")
def day(spec: PlantSpec) -> DayContext:
    return make_day(spec, "2025-05-01", seed=1, forecast_noise=False)


@pytest.fixture(scope="module")
def twin(spec: PlantSpec) -> TwinModel:
    return TwinModel(spec)


@pytest.fixture(scope="module")
def plans(spec: PlantSpec, day: DayContext) -> np.ndarray:
    """0: feasible base; 1: feasible, colder supply water (costlier); 2: infeasible, cheaper;
    3: feasible, chillers +5 kW_th (more tank slack, slightly costlier)."""
    ctx = day.context_array()
    u0 = base_plan(spec, ctx)
    u1 = u0.copy()
    u1[:, A["t_chws_c"]] = spec.chillers.t_chws_min_c
    u2 = over_discharge(spec, u0)
    u3 = u0.copy()
    u3[:, A["q_ch_kw"]] += 5.0
    return np.stack([u0, u1, u2, u3])


@pytest.fixture(scope="module")
def results(twin: TwinModel, spec: PlantSpec, day: DayContext, plans: np.ndarray
            ) -> RolloutResult:
    return twin.predict(plans, initial_state(spec), day.context_array(), day)


def test_feasible_first_then_cheapest(results: RolloutResult) -> None:
    feas = results.feasible().numpy()
    cost = results.total_cost.numpy()
    assert list(feas) == [True, True, False, True]
    assert cost[2] < cost[0] < cost[1]  # the infeasible plan is the cheapest
    sel = select_plan(results)
    assert sel.feasible_count == 3
    assert sel.index == int(np.argmin(np.where(feas, cost, np.inf)))
    assert sel.index != 2
    assert sel.ranking[-1] == 2  # infeasible plans rank last
    np.testing.assert_allclose(sel.scores, cost)
    rep = sel.report
    assert rep["selected"] == sel.index and rep["constraint_report"]["feasible"]
    assert rep["selected_total_cost_inr"] == pytest.approx(cost[sel.index])


def test_ties_broken_by_largest_slack(results: RolloutResult) -> None:
    slack = results.min_slack().numpy()
    feas = results.feasible().numpy()
    # every feasible plan within the tie tolerance: the largest slack wins
    sel = select_plan(results, tie_tol=1e9)
    assert sel.index == int(np.argmax(np.where(feas, slack, -np.inf)))


def test_list_input_matches_batched(results: RolloutResult) -> None:
    singles = [results.select(i) for i in range(results.n)]
    a, b = select_plan(results), select_plan(singles)
    assert a.index == b.index
    np.testing.assert_allclose(a.scores, b.scores)
    np.testing.assert_array_equal(a.ranking, b.ranking)


def test_none_when_nothing_feasible(results: RolloutResult) -> None:
    sel = select_plan(results.select([2]))
    assert sel.index is None and sel.feasible_count == 0 and not sel.found
    assert sel.report["selected"] is None


def test_co2_objectives(results: RolloutResult) -> None:
    co2 = results.outputs["co2_kg"].sum(dim=1).numpy()
    sel = select_plan(results, objective="co2")
    np.testing.assert_allclose(sel.scores, co2)
    w = 10.0
    sel_w = select_plan(results, co2_weight=w)
    np.testing.assert_allclose(sel_w.scores, results.total_cost.numpy() + w * co2)
    with pytest.raises(ValueError):
        select_plan(results, objective="speed")


def test_scenario_results_robust(twin: TwinModel, spec: PlantSpec, day: DayContext,
                                 plans: np.ndarray, results: RolloutResult) -> None:
    # a hotter scenario: +40 % space cooling; plans without margin can fail there
    ctx = day.context_array().copy()
    from veritwin.schema import C

    ctx[:, C["space_cooling_kw"]] *= 1.4
    hot = twin.predict(plans, initial_state(spec), ctx, day)
    sel = select_plan(results, scenario_results=[hot])
    both = results.feasible().numpy() & hot.feasible().numpy()
    assert sel.feasible_count == int(both.sum())
    if sel.index is not None:
        assert both[sel.index]
    expected = (results.total_cost.numpy() + hot.total_cost.numpy()) / 2.0
    np.testing.assert_allclose(sel.scores, expected)
    with pytest.raises(ValueError):
        select_plan(results, scenario_results=[hot.select([0])])
