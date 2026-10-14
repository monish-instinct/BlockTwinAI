"""Constraint set (acceptance 5): every required constraint fires on a violating plan and stays
<= 0 on a feasible one; plus the min-PLR band, terminal placement, bounds and the report."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
import torch

from tests.twin.plans import feasible_plan
from veritwin.context.scenarios import make_day
from veritwin.schema import A, DayContext, X
from veritwin.spec import PlantSpec
from veritwin.twin.constraints import (
    ACTION_BOUND_CONSTRAINTS,
    ALL_CONSTRAINTS,
    EXTRA_CONSTRAINTS,
    MIN_PLR_DEADBAND_KW,
    REQUIRED_CONSTRAINTS,
    ConstraintSet,
    constraint_report,
)
from veritwin.twin.model import TwinModel, initial_state

Plan = tuple[np.ndarray, np.ndarray]


def _set(col: str, steps: slice | int, value: float) -> Callable[[np.ndarray, np.ndarray], Plan]:
    def f(u: np.ndarray, x: np.ndarray) -> Plan:
        u[steps, A[col]] = value
        return u, x
    return f


def _tank_overcharge(u: np.ndarray, x: np.ndarray) -> Plan:
    u[:40, A["q_ch_kw"]] = np.minimum(u[:40, A["q_ch_kw"]] + 300.0, 700.0)
    return u, x


def _tank_empty(u: np.ndarray, x: np.ndarray) -> Plan:
    u[:12, A["q_ch_kw"]] = 0.0
    x[X["tes_soc"]] = 0.03
    return u, x


def _ramp(u: np.ndarray, x: np.ndarray) -> Plan:
    u[50, A["q_ch_kw"]] = u[49, A["q_ch_kw"]] - 300.0
    return u, x


def _warm_charge(u: np.ndarray, x: np.ndarray) -> Plan:
    """Night charging with 9 degC supply: the plant's tank cannot pass SOC 0.625 that way."""
    u[:16, A["q_ch_kw"]] += 300.0
    u[:16, A["t_chws_c"]] = 9.0
    return u, x


def _grid(u: np.ndarray, x: np.ndarray) -> Plan:
    u[28:32, A["q_ch_kw"]] = 700.0
    u[28:32, A["p_bat_kw"]] = 250.0
    return u, x


VIOLATIONS: dict[str, Callable[[np.ndarray, np.ndarray], Plan]] = {
    "tes_soc_min": _set("q_ch_kw", slice(30, None), 0.0),
    "tes_soc_max": _tank_overcharge,
    "bat_soc_min": _set("p_bat_kw", slice(0, 6), -250.0),
    "bat_soc_max": _set("p_bat_kw", slice(0, 6), 250.0),
    "cooling_unmet": _tank_empty,
    "chiller_capacity": _set("q_ch_kw", 50, 760.0),
    "chiller_min_plr": _set("q_ch_kw", 50, 50.0),
    "chiller_ramp": _ramp,
    "t_chws_bounds": _set("t_chws_c", 10, 4.5),
    "bat_power_limit": _set("p_bat_kw", 10, 300.0),
    "grid_import_limit": _grid,
    "run_bounds": _set("run_m1", 10, 1.3),
    "machine_window": _set("run_m2", 4, 1.0),          # 01:00, m2 allowed 06:00-22:00
    "production_quota": _set("run_m3", slice(None), 0.0),
    "tes_charge_temp": _warm_charge,
}


def test_names_kinds_scales(twin: TwinModel, day: DayContext) -> None:
    cs = twin.constraints_for(day)
    assert cs.names == ALL_CONSTRAINTS and set(VIOLATIONS) == set(ALL_CONSTRAINTS)
    assert ALL_CONSTRAINTS == REQUIRED_CONSTRAINTS + EXTRA_CONSTRAINTS
    assert len(cs) == 15 and cs.index("production_quota") == 13
    assert cs.index("tes_charge_temp") == 14
    kinds = dict(zip(cs.names, cs.kinds, strict=True))
    assert kinds.pop("production_quota") == "terminal"
    assert set(kinds.values()) == {"step"}
    assert all(s > 0 for s in cs.scales)
    flagged = {n for n, b in zip(cs.names, cs.action_bound, strict=True) if b}
    assert flagged == set(ACTION_BOUND_CONSTRAINTS)
    assert twin.constraints_for(day) is cs                 # cached per day object


@pytest.mark.parametrize(("date", "seed"), [("2025-05-01", 1), ("2025-01-15", 2),
                                            ("2025-08-20", 3)])
def test_feasible_plan_has_no_positive_margin(spec: PlantSpec, twin: TwinModel, x0: np.ndarray,
                                              date: str, seed: int) -> None:
    d = make_day(spec, date, seed=seed, forecast_noise=False)
    c = d.context_array()
    r = twin.predict(feasible_plan(spec, c), x0, c, d)
    assert float(r.margins.max()) <= 0.0
    assert bool(r.feasible()[0])
    rep = r.report(0)
    assert rep["feasible"] and rep["n_violations"] == 0 and rep["first_violation"] is None
    assert rep["max_margin"] <= 0.0
    json.dumps(rep, allow_nan=False)


@pytest.mark.parametrize("name", ALL_CONSTRAINTS)
def test_each_constraint_fires(name: str, twin: TwinModel, feasible_u: np.ndarray,
                               day: DayContext, ctx: np.ndarray, x0: np.ndarray) -> None:
    u, x = VIOLATIONS[name](feasible_u.copy(), x0.copy())
    r = twin.predict(u, x, ctx, day)
    g = r.margin(name)[0]
    assert float(g.max()) > 0.0, f"{name} did not fire"
    rep = r.report(0)
    assert not rep["feasible"]
    assert rep["constraints"][name]["n_violating_steps"] >= 1
    first = rep["constraints"][name]["first_violating_step"]
    assert first == int(torch.nonzero(g > 0)[0])
    base = twin.predict(feasible_u, x0, ctx, day)
    assert float(base.margin(name).max()) <= 0.0


def test_min_plr_band(spec: PlantSpec, twin: TwinModel, feasible_u: np.ndarray, day: DayContext,
                      ctx: np.ndarray, x0: np.ndarray) -> None:
    """Positive only for DEADBAND < q < min_plr x one unit's capacity; negative at q = 0."""
    u = feasible_u.copy()
    q = np.linspace(0.0, 2.0 * 0.5 * spec.chillers.capacity_kw_th, 96)
    u[:, A["q_ch_kw"]] = q
    r = twin.predict(u, x0, ctx, day)
    g = r.margin("chiller_min_plr")[0].numpy()
    q_min = spec.chillers.min_plr * r.outputs["cap_unit_kw"][0].numpy()
    inside = (q > MIN_PLR_DEADBAND_KW) & (q < q_min)
    assert inside.sum() > 20
    assert (g[inside] > 0).all() and (g[~inside] <= 0).all()
    assert g[0] < -0.05                                    # chiller off: clearly satisfied
    assert (q[g > 0] > 0).all() and (q[g > 0] < q_min[g > 0]).all()


def test_production_quota_is_terminal(twin: TwinModel, feasible_u: np.ndarray,
                                      day: DayContext, ctx: np.ndarray, x0: np.ndarray) -> None:
    r = twin.predict(feasible_u, x0, ctx, day)
    k = r.constraint_names.index("production_quota")
    steps = sorted({day.deadline_step[m] - 1 for m in ("m1", "m2", "m3")})
    g = r.margins[0, :, k].numpy()
    mask = np.zeros(96, dtype=bool)
    mask[steps] = True
    assert (g[~mask] == 0).all() and (g[mask] < 0).all()
    assert (r.active[:, k] == mask).all() and r.active[:, :k].all()
    # expected margin: max over machines of (quota - made) / quota, scaled by 1 %
    made = {m: float(r.states[0, day.deadline_step[m], X[f"prod_{m}"]]) for m in day.quotas}
    expected = max((day.quotas[m] - made[m]) / day.quotas[m] for m in day.quotas) / 0.01
    assert g[steps[0]] == pytest.approx(expected)
    rep = r.report(0)
    assert rep["constraints"]["production_quota"]["max_margin"] == pytest.approx(expected)
    # without the active mask the zero-filled terminal entries are not taken for slack
    plain = constraint_report(r.margins[0], r.constraint_names)
    assert plain["constraints"]["production_quota"]["max_margin"] == pytest.approx(expected)
    assert plain["min_slack"] == rep["min_slack"] and plain["max_margin"] == rep["max_margin"]


def test_deadline_placement_edges(spec: PlantSpec, twin: TwinModel, feasible_u: np.ndarray,
                                  day: DayContext, ctx: np.ndarray, x0: np.ndarray) -> None:
    d2 = replace(day, deadline_step={"m1": 0, "m2": 200, "m3": 40}, quotas={"m1": 0.0,
                                                                          "m2": 300.0,
                                                                          "m3": 400.0})
    cs = ConstraintSet.from_spec(spec, d2)
    act = cs.active_mask()[:, cs.index("production_quota")]
    assert np.flatnonzero(act).tolist() == [0, 39, 95]
    r = twin.predict(feasible_u, x0, ctx, d2)
    g = r.margin("production_quota")[0]
    assert float(g[0]) <= 0.0                              # zero quota is always met
    assert float(g[39]) > 0.0                              # m3 cannot make 400 by 10:00


def test_action_bounds(spec: PlantSpec, twin: TwinModel, day: DayContext) -> None:
    lo, hi = twin.constraints_for(day).action_bounds()
    assert lo.shape == hi.shape == (96, 6)
    ch, bat = spec.chillers, spec.battery
    assert (hi[:, A["q_ch_kw"]] == ch.total_capacity_kw_th).all() and (lo[:, 0] == 0).all()
    assert (lo[:, A["t_chws_c"]] == ch.t_chws_min_c).all()
    assert (hi[:, A["t_chws_c"]] == ch.t_chws_max_c).all()
    assert (lo[:, A["p_bat_kw"]] == -bat.p_max_kw).all()
    for m in ("m1", "m2", "m3"):
        np.testing.assert_array_equal(hi[:, A[f"run_{m}"]], day.allowed_steps[m].astype(float))
        assert (lo[:, A[f"run_{m}"]] == 0).all()


def test_report_details(twin: TwinModel, feasible_u: np.ndarray, day: DayContext,
                        ctx: np.ndarray, x0: np.ndarray) -> None:
    u = feasible_u.copy()
    u[10, A["t_chws_c"]] = 4.5
    u[12:15, A["t_chws_c"]] = 9.5
    u[20, A["run_m1"]] = 1.2
    r = twin.predict(np.stack([u, feasible_u]), x0, ctx, day)
    rep = constraint_report(r.margins[0].numpy(), r.constraint_names, active=r.active,
                            kinds=r.constraint_kinds)
    t = rep["constraints"]["t_chws_bounds"]
    assert t["first_violating_step"] == 10 and t["n_violating_steps"] == 4
    assert t["max_margin"] == pytest.approx(1.0 / 0.25) and t["argmax_step"] == 10
    assert t["kind"] == "step"
    assert rep["first_violation"] == {"step": 10, "constraint": "t_chws_bounds"}
    # run 1.2 breaks run_bounds and the window's upper bound (1 inside, 0 outside)
    assert rep["constraints"]["run_bounds"]["first_violating_step"] == 20
    assert rep["constraints"]["machine_window"]["first_violating_step"] == 20
    assert rep["n_violations"] == 6 and not rep["feasible"]
    assert rep["min_slack"] == -rep["max_margin"]
    json.dumps(rep, allow_nan=False)
    assert r.feasible().tolist() == [False, True]
    with pytest.raises(ValueError, match="one plan"):
        constraint_report(r.margins, r.constraint_names)
    assert constraint_report(r.margins[1:], r.constraint_names)["feasible"]
    tol_rep = constraint_report(r.margins[0], r.constraint_names, tol=10.0)
    assert tol_rep["feasible"]


def test_raw_margins_are_physical(spec: PlantSpec, twin: TwinModel, feasible_u: np.ndarray,
                                  day: DayContext, ctx: np.ndarray) -> None:
    x = initial_state(spec)
    r = twin.predict(feasible_u, x, ctx, day)
    cs = twin.constraints_for(day)
    raw = cs.evaluate_raw(r.states, r.outputs, torch.tensor(feasible_u[None]),
                          torch.tensor(ctx))
    soc = r.states[0, 1:, X["tes_soc"]]
    torch.testing.assert_close(raw["tes_soc_min"][0], spec.storage.soc_min - soc)
    for k, name in enumerate(cs.names):
        torch.testing.assert_close(raw[name] / cs.scales[k], r.margins[..., k])


# ---- slack summaries (review finding: degenerate 0 / -0.0 slack) -----------------------------------
def test_slack_ignores_action_bounds_and_is_canonical(twin: TwinModel, feasible_u: np.ndarray,
                                                      day: DayContext, ctx: np.ndarray,
                                                      x0: np.ndarray) -> None:
    more = feasible_u.copy()
    more[:, A["q_ch_kw"]] += 20.0                      # more cooling: a bit more tank room
    r = twin.predict(np.stack([feasible_u, more]), x0, ctx, day)
    rep = r.report(0)
    assert rep["feasible"] and rep["action_bounds_ok"]
    # idle machines and t_chws on a bound sit at exactly 0 on the action-bound constraints ...
    assert rep["max_action_bound_margin"] == 0.0
    for n in ACTION_BOUND_CONSTRAINTS:
        assert rep["constraints"][n]["action_bound"]
    # ... which no longer pins the overall slack at 0 / -0.0
    phys = [e["max_margin"] for n, e in rep["constraints"].items()
            if not e["action_bound"] and e["max_margin"] is not None]
    assert rep["max_margin"] == max(phys) < 0.0 and rep["min_slack"] == -max(phys) > 0.0
    slack = r.min_slack()
    assert slack.shape == (2,) and float(slack[0]) == pytest.approx(rep["min_slack"])
    assert float(r.max_margin()[0]) == 0.0            # includes the action bounds (feasibility)
    assert float(r.max_margin(include_action_bounds=False)[0]) == rep["max_margin"]
    assert float(slack[1]) != float(slack[0])          # plans can now be ranked by slack
    # an action-bound violation still makes the plan infeasible
    bad = feasible_u.copy()
    bad[10, A["run_m1"]] = 1.2
    rb = twin.predict(bad, x0, ctx, day).report(0)
    assert not rb["feasible"] and not rb["action_bounds_ok"]
    assert rb["max_action_bound_margin"] == pytest.approx(0.2 / 0.05)
    # -0.0 is written as 0.0 so report JSON (and its hash) is canonical
    names = ("tes_soc_min", "run_bounds")
    z = constraint_report(np.array([[-0.0, -0.0]]), names)
    assert json.dumps(z).count("-0.0") == 0 and z["min_slack"] == 0.0
    assert z["max_action_bound_margin"] == 0.0 and z["max_margin"] == 0.0
    custom = constraint_report(np.array([[-1.0, -0.5]]), names, action_bound=[False, False])
    assert custom["max_margin"] == -0.5 and custom["max_action_bound_margin"] is None


# ---- charging temperature (review finding: t_chws did not affect the tank) --------------------------
def test_tes_charge_temp_band(spec: PlantSpec, twin: TwinModel, feasible_u: np.ndarray,
                              day: DayContext, ctx: np.ndarray, x0: np.ndarray) -> None:
    st = spec.storage
    for t_sup, fires in ((6.0, False), (7.0, False), (8.0, True), (9.0, True)):
        u = feasible_u.copy()
        u[:16, A["q_ch_kw"]] += 150.0                  # SOC 0.5 -> about 0.8 by 04:00
        u[:16, A["t_chws_c"]] = t_sup
        r = twin.predict(u, x0, ctx, day)
        g = r.margin("tes_charge_temp")[0]
        soc = r.states[0, 1:17, X["tes_soc"]]
        ceiling = (st.t_discharged_c - t_sup) / (st.t_discharged_c - st.t_charged_c)
        assert bool((g[:16] > 0).any()) == fires == bool((soc > ceiling).any()), t_sup
    # discharging or holding with warm supply water is fine, whatever the SOC
    u = feasible_u.copy()
    u[:, A["t_chws_c"]] = 9.0
    u[:, A["q_ch_kw"]] -= 10.0                         # slight net discharge every step
    x = x0.copy()
    x[X["tes_soc"]] = 0.9
    g = twin.predict(u, x, ctx, day).margin("tes_charge_temp")[0]
    assert float(g.max()) <= 0.0
    # rate part: 9 degC supply limits charging to 1.2 * 500 * 5 / 8 = 375 kW_th from an emptyish tank
    u = feasible_u.copy()
    x[X["tes_soc"]] = 0.2
    q_load = twin.predict(u, x, ctx, day).outputs["q_load_kw"][0, 0].item()
    u[0, A["t_chws_c"]] = 9.0
    for q_tes, fires in ((360.0, False), (390.0, True)):
        u[0, A["q_ch_kw"]] = q_load + q_tes
        g0 = float(twin.predict(u, x, ctx, day).margin("tes_charge_temp")[0, 0])
        assert (g0 > 0) == fires, q_tes


def test_tes_charge_temp_agrees_with_plant_tank(spec: PlantSpec, twin: TwinModel,
                                                feasible_u: np.ndarray, day: DayContext,
                                                ctx: np.ndarray, x0: np.ndarray) -> None:
    """Plans the twin passes are plans the stratified tank (module A) can carry out."""
    from veritwin.plant.storage import StratifiedTank

    for t_sup in (6.0, 7.0, 8.0, 9.0):
        tank = StratifiedTank(spec.storage)
        tank.set_soc(0.5)
        realised = []
        for _ in range(16):
            realised.append(tank.step(500.0, t_sup, spec.storage.t_discharged_c, 30.0, 900.0)
                            .q_tes_kw)
        u = feasible_u.copy()
        x = x0.copy()
        x[X["tes_soc"]] = 0.5
        q_load = twin.predict(u, x, ctx, day).outputs["q_load_kw"][0, :16].numpy()
        u[:16, A["q_ch_kw"]] = q_load + 500.0
        u[:16, A["t_chws_c"]] = t_sup
        r = twin.predict(u, x, ctx, day)
        g = r.margin("tes_charge_temp")[0, :16].numpy()
        soc = r.states[0, 1:17, X["tes_soc"]].numpy()
        twin_ok = g <= 0.0
        if t_sup == 6.0:
            # cold charging: only the twin's own SOC limits matter (tes_soc_max flags the fill)
            assert twin_ok.all() and soc[-1] == pytest.approx(1.0, abs=1e-3)
            assert float(r.margin("tes_soc_max")[0, :16].max()) > 0.0
        else:
            # wherever warm supply water makes the plant fall short of the charge the twin
            # books, the twin flags the step
            q_twin = r.outputs["q_tes_kw"][0, :16].numpy()
            plant_short = np.asarray(realised) < q_twin - 1.0
            assert plant_short.any()
            # the plant's thermocline taper may start one step before the twin's ceiling
            # (lumped model, also seen at 6 degC near full); after that every short step is
            # flagged, and the first one falls short by little
            t0 = int(np.argmax(plant_short))
            assert not (twin_ok[t0 + 1:] & plant_short[t0 + 1:]).any(), (t_sup, realised, g)
            assert realised[t0] > 0.85 * q_twin[t0] or not twin_ok[t0]
            assert not twin_ok.all()
            assert tank.soc() < soc[-1]                # the lumped twin alone overestimates SOC
