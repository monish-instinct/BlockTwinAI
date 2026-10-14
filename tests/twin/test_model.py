"""TwinModel physics: shapes, balances, tank limits, battery, production, costs, parameters."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.twin.plans import random_plans
from veritwin.context.tariff import TariffModel
from veritwin.schema import D_U, D_X, STATES, A, C, DayContext, X
from veritwin.spec import PlantSpec
from veritwin.twin.constraints import ALL_CONSTRAINTS, REQUIRED_CONSTRAINTS
from veritwin.twin.model import OUTPUT_KEYS, TwinModel, initial_state
from veritwin.twin.params import TwinParams

CONTRACT_OUTPUTS = ("p_grid_kw", "p_chiller_kw", "p_aux_kw", "q_load_kw", "q_tes_kw",
                    "q_unmet_kw", "q_spill_kw", "pv_used_kw", "cost_inr", "co2_kg")


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def test_shapes_and_keys(twin: TwinModel, spec: PlantSpec, day: DayContext, ctx: np.ndarray,
                         x0: np.ndarray) -> None:
    u = random_plans(spec, 5, seed=1)
    r = twin.rollout(u, x0, ctx, day)
    assert r.states.shape == (5, 97, D_X)
    assert r.margins.shape == (5, 96, len(ALL_CONSTRAINTS))
    assert r.constraint_names == ALL_CONSTRAINTS
    assert r.constraint_names[: len(REQUIRED_CONSTRAINTS)] == REQUIRED_CONSTRAINTS
    assert set(CONTRACT_OUTPUTS) <= set(r.outputs) and tuple(r.outputs) == OUTPUT_KEYS
    assert all(v.shape == (5, 96) for v in r.outputs.values())
    assert r.energy_cost.shape == r.demand_cost.shape == r.total_cost.shape == (5,)
    assert r.step_evals == 5 * 96 and r.start == 0
    np.testing.assert_array_equal(_np(r.states[:, 0]), np.broadcast_to(x0, (5, D_X)))
    assert r.states.dtype == torch.float64
    assert all(torch.isfinite(v).all() for v in r.outputs.values())


def test_input_variants(twin: TwinModel, feasible_u: np.ndarray, ctx: np.ndarray,
                        day: DayContext, x0: np.ndarray) -> None:
    a = twin.predict(feasible_u, x0, ctx, day)                       # [T, D_U], numpy
    b = twin.predict(torch.tensor(feasible_u[None]), torch.tensor(x0[None]),
                     torch.tensor(ctx), day)
    torch.testing.assert_close(a.states, b.states)
    c = twin.predict(np.stack([feasible_u] * 3), np.stack([x0] * 3), ctx, day)
    torch.testing.assert_close(c.total_cost, a.total_cost.expand(3))
    with pytest.raises(ValueError):
        twin.rollout(feasible_u[:, :5], x0, ctx, day)
    with pytest.raises(ValueError):
        twin.rollout(feasible_u, x0, ctx[:-1], day)
    with pytest.raises(ValueError):
        twin.rollout(feasible_u, x0[:5], ctx, day)
    with pytest.raises(ValueError):
        twin.rollout(feasible_u, None, ctx, day)


def test_cooling_balance(twin: TwinModel, spec: PlantSpec, day: DayContext, ctx: np.ndarray,
                         x0: np.ndarray) -> None:
    """q_tes = q_ch - q_load + unmet - spill; tank rate limits; load = space + machine heat."""
    u = random_plans(spec, 16, seed=2)
    xs = np.stack([x0] * 16)
    xs[:, X["tes_soc"]] = np.linspace(0.0, 1.0, 16)
    r = twin.predict(u, xs, ctx, day)
    o = {k: _np(v) for k, v in r.outputs.items()}
    np.testing.assert_allclose(o["q_tes_kw"], o["q_ch_kw"] - o["q_load_kw"] + o["q_unmet_kw"]
                               - o["q_spill_kw"], atol=1e-9)
    st = spec.storage
    assert o["q_tes_kw"].max() <= st.max_charge_kw_th + 1e-9
    assert o["q_tes_kw"].min() >= -st.max_discharge_kw_th - 1e-9
    assert (o["q_unmet_kw"] >= 0).all() and (o["q_spill_kw"] >= 0).all()
    p = TwinParams.from_spec(spec)
    run = np.clip(u[..., [A["run_m1"], A["run_m2"], A["run_m3"]]], 0, 1)
    p_m = np.array(p.machine("p_idle")) + (np.array(p.machine("p_run"))
                                            - np.array(p.machine("p_idle"))) * run
    q_load = ctx[:, C["space_cooling_kw"]] + (p_m * np.array(p.machine("heat_frac"))).sum(-1)
    np.testing.assert_allclose(o["q_load_kw"], q_load, rtol=1e-12)
    np.testing.assert_allclose(o["p_machines_kw"], p_m.sum(-1), rtol=1e-12)


def test_tank_soc_update(twin: TwinModel, spec: PlantSpec, feasible_u: np.ndarray,
                         day: DayContext, ctx: np.ndarray, x0: np.ndarray) -> None:
    r = twin.predict(feasible_u, x0, ctx, day)
    soc = _np(r.states[0, :, X["tes_soc"]])
    p = TwinParams.from_spec(spec)
    expected = np.diff(soc) * p.tes_capacity_kwh / spec.time.dt_h
    q_tes = _np(r.outputs["q_tes_kw"][0])
    np.testing.assert_allclose(expected, q_tes - p.tes_gain_kw, atol=1e-9)
    assert float(r.outputs["q_unmet_kw"].max()) == 0.0
    assert float(r.outputs["q_spill_kw"].max()) == 0.0


def test_empty_tank_gives_unmet_cooling(twin: TwinModel, spec: PlantSpec, feasible_u: np.ndarray,
                                        day: DayContext, ctx: np.ndarray) -> None:
    u = feasible_u.copy()
    u[:, A["q_ch_kw"]] = 0.0
    x = initial_state(spec, tes_soc=0.05)
    r = twin.predict(u, x, ctx, day)
    soc = _np(r.states[0, 1:, X["tes_soc"]])
    unmet = _np(r.outputs["q_unmet_kw"][0])
    load = _np(r.outputs["q_load_kw"][0])
    empty_before = np.concatenate([[False], soc[:-1] == 0.0])
    assert empty_before.sum() > 80
    np.testing.assert_allclose(unmet[empty_before], load[empty_before], rtol=1e-12)
    np.testing.assert_allclose(_np(r.outputs["q_tes_kw"][0])[empty_before], 0.0, atol=1e-9)
    # served cooling from the tank never exceeds what it held
    served = -(_np(r.outputs["q_tes_kw"][0])).sum() * spec.time.dt_h
    assert served <= 0.05 * spec.storage.capacity_kwh_th + 1e-9
    assert (soc >= 0).all()


def test_full_tank_spills_and_rate_limits(spec: PlantSpec, feasible_u: np.ndarray,
                                          day: DayContext, ctx: np.ndarray) -> None:
    tw = TwinModel(spec)
    u = feasible_u.copy()
    u[:, A["q_ch_kw"]] = spec.chillers.total_capacity_kw_th
    r = tw.predict(u, initial_state(spec, tes_soc=0.9), ctx, day)
    o = {k: _np(v[0]) for k, v in r.outputs.items()}
    soc = _np(r.states[0, :, X["tes_soc"]])
    assert soc.max() <= 1.0 and soc.max() > 0.999 - 1e-3
    assert o["q_spill_kw"].max() > 0.0
    over = o["q_tes_req_kw"] > spec.storage.max_charge_kw_th
    assert over.any()
    assert (o["q_spill_kw"][over] >= o["q_tes_req_kw"][over]
            - spec.storage.max_charge_kw_th - 1e-9).all()
    # discharge-rate limit: a load above max_discharge with chillers off is partly unmet
    tw2 = TwinModel(spec, TwinParams.from_spec(spec).replace(space_cooling_scale=4.0))
    u2 = feasible_u.copy()
    u2[:, A["q_ch_kw"]] = 0.0
    ctx4 = np.repeat(ctx[40:41], 4, axis=0)          # four steps of a warm afternoon
    r2 = tw2.predict(u2[:4], initial_state(spec, tes_soc=0.95), ctx4, _short_day(day, 4))
    o2 = {k: _np(v[0]) for k, v in r2.outputs.items()}
    assert (o2["q_load_kw"] > spec.storage.max_discharge_kw_th).all()
    np.testing.assert_allclose(o2["q_unmet_kw"], o2["q_load_kw"]
                               - spec.storage.max_discharge_kw_th, rtol=1e-12)


def _short_day(day: DayContext, T: int) -> DayContext:
    from dataclasses import replace
    return replace(day, frame=day.frame.iloc[:T], actual=day.actual.iloc[:T],
                   allowed_steps={k: v[:T] for k, v in day.allowed_steps.items()},
                   deadline_step={k: min(v, T) for k, v in day.deadline_step.items()})


def test_electric_balance_and_pv(twin: TwinModel, spec: PlantSpec, day: DayContext,
                                 ctx: np.ndarray, x0: np.ndarray) -> None:
    u = random_plans(spec, 32, seed=3)
    r = twin.predict(u, x0, ctx, day)
    o = {k: _np(v) for k, v in r.outputs.items()}
    site = o["p_base_kw"] + o["p_machines_kw"] + o["p_chiller_kw"] + o["p_aux_kw"] + o["p_bat_kw"]
    np.testing.assert_allclose(o["p_site_kw"], site, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(o["p_grid_kw"] - o["p_export_kw"], site - o["pv_used_kw"],
                               atol=1e-9)
    assert (o["p_grid_kw"] >= 0).all() and (o["p_export_kw"] >= 0).all()
    assert (o["pv_used_kw"] >= 0).all()
    assert (o["pv_used_kw"] <= ctx[:, C["pv_avail_kw"]] + 1e-9).all()
    assert (o["pv_used_kw"] <= np.maximum(site, 0) + 1e-9).all()
    assert (o["p_grid_kw"] * o["p_export_kw"] == 0).all()
    dt = spec.time.dt_h
    np.testing.assert_allclose(o["cost_inr"], o["p_grid_kw"] * dt * ctx[:, C["price_inr_per_kwh"]])
    co2 = spec.emissions.grid_kg_co2_per_kwh
    np.testing.assert_allclose(o["co2_kg"], o["p_grid_kw"] * dt * co2)


def test_battery_soc_with_efficiencies(twin: TwinModel, spec: PlantSpec, feasible_u: np.ndarray,
                                       day: DayContext, ctx: np.ndarray, x0: np.ndarray) -> None:
    u = feasible_u.copy()
    u[:8, A["p_bat_kw"]] = 100.0
    u[8:16, A["p_bat_kw"]] = -80.0
    u[16, A["p_bat_kw"]] = 400.0           # clipped to p_max
    r = twin.predict(u, x0, ctx, day)
    soc = _np(r.states[0, :, X["bat_soc"]])
    b = spec.battery
    dt = spec.time.dt_h
    np.testing.assert_allclose(np.diff(soc)[:8], b.eff_charge * 100 * dt / b.capacity_kwh)
    np.testing.assert_allclose(np.diff(soc)[8:16], -80 * dt / b.eff_discharge / b.capacity_kwh)
    np.testing.assert_allclose(np.diff(soc)[16], b.eff_charge * b.p_max_kw * dt / b.capacity_kwh)
    assert float(r.outputs["p_bat_kw"][0, 16]) == b.p_max_kw


def test_production_counts(twin: TwinModel, spec: PlantSpec, feasible_u: np.ndarray,
                           day: DayContext, ctx: np.ndarray) -> None:
    x = initial_state(spec, prod_m1=12.0)
    r = twin.predict(feasible_u, x, ctx, day)
    for i, m in enumerate(spec.machines):
        made = m.units_per_hour * feasible_u[:, A[f"run_{m.id}"]].sum() * spec.time.dt_h
        start = 12.0 if i == 0 else 0.0
        assert float(r.states[0, -1, X[f"prod_{m.id}"]]) == pytest.approx(start + made)


def test_costs_peak_and_demand(twin: TwinModel, spec: PlantSpec, day: DayContext,
                               ctx: np.ndarray, x0: np.ndarray) -> None:
    """Acceptance 4: total_cost = sum(cost_inr) + demand charge; matches the tariff model."""
    u = random_plans(spec, 8, seed=4)
    r = twin.predict(u, x0, ctx, day)
    tariff = TariffModel(spec)
    grid = _np(r.outputs["p_grid_kw"])
    peak = _np(r.states[:, -1, X["peak_grid_kw"]])
    np.testing.assert_allclose(peak, grid.max(axis=1))
    np.testing.assert_allclose(_np(r.states[:, 1:, X["peak_grid_kw"]]),
                               np.maximum.accumulate(grid, axis=1))
    np.testing.assert_allclose(_np(r.total_cost),
                               _np(r.outputs["cost_inr"]).sum(1) + _np(r.demand_cost),
                               rtol=1e-12)
    np.testing.assert_allclose(_np(r.energy_cost), _np(r.outputs["cost_inr"]).sum(1))
    for i in range(8):
        bill = tariff.day_cost(grid[i], day.frame.index)
        assert float(r.energy_cost[i]) == pytest.approx(bill["energy_inr"], rel=1e-12)
        assert float(r.demand_cost[i]) == pytest.approx(bill["demand_inr"], rel=1e-12)
        assert float(r.total_cost[i]) == pytest.approx(bill["total_inr"], rel=1e-12)
    # a carried peak above anything today sets the demand charge
    x = x0.copy()
    x[X["peak_grid_kw"]] = 2000.0
    r2 = twin.predict(u, x, ctx, day)
    np.testing.assert_allclose(_np(r2.demand_cost), tariff.demand_charge_per_day(2000.0))


def test_parameter_gradients(spec: PlantSpec, day: DayContext, ctx: np.ndarray,
                             x0: np.ndarray, feasible_u: np.ndarray) -> None:
    tw = TwinModel(spec)
    u = np.stack([feasible_u, random_plans(spec, 1, seed=5)[0]])
    r = tw.rollout(u, x0, ctx, day)
    loss = (r.total_cost.sum() + r.states[:, -1, X["tes_soc"]].sum() * 1e3
            + r.states[:, -1, X["bat_soc"]].sum() * 1e3 + r.states[:, -1, 2:5].sum())
    loss.backward()
    grads = {n: p.grad for n, p in [*tw.log_params.items(), *tw.lin_params.items()]}
    assert set(grads) == set(TwinParams.calibratable_names())
    assert all(g is not None and torch.isfinite(g) for g in grads.values())
    for name in ("cop_scale", "tes_capacity_kwh", "tes_gain_kw", "aux_kw_per_on", "pv_scale",
                 "base_load_bias_kw", "space_cooling_scale", "p_run_m1", "heat_frac_m3",
                 "rate_m2", "bat_eff_ch", "bat_eff_dis", "tower_approach_k"):
        assert float(grads[name]) != 0.0, name


def test_params_round_trip_and_trainable(spec: PlantSpec) -> None:
    p = TwinParams.from_spec(spec).replace(cop_scale=0.9, base_load_bias_kw=-4.0, rate_m1=55.0)
    tw = TwinModel(spec, p)
    q = tw.to_params()
    for name in TwinParams.names():
        assert getattr(q, name) == pytest.approx(getattr(p, name), rel=1e-12, abs=1e-12)
    tw.set_params(TwinParams.from_spec(spec))
    assert float(tw.value("cop_scale").detach()) == pytest.approx(1.0)
    chosen = tw.set_trainable(["cop_scale", "tes_gain_kw"])
    assert chosen == ("cop_scale", "tes_gain_kw")
    assert {n for n, prm in tw.log_params.items() if prm.requires_grad} == set(chosen)
    assert not tw.lin_params["base_load_bias_kw"].requires_grad
    with pytest.raises(ValueError):
        tw.set_trainable(["cap_ft_c0"])
    tw.set_trainable()
    assert all(prm.requires_grad for prm in tw.parameters())
    # efficiency pushed above 1 by an optimiser is clamped in the forward pass
    with torch.no_grad():
        tw.log_params["bat_eff_ch"].fill_(0.1)
    assert float(tw.value("bat_eff_ch").detach()) == 1.0


def test_float32_and_states_order(spec: PlantSpec, feasible_u: np.ndarray, day: DayContext,
                                  ctx: np.ndarray, x0: np.ndarray) -> None:
    tw64 = TwinModel(spec)
    tw32 = TwinModel(spec, dtype=torch.float32)
    r64 = tw64.predict(feasible_u, x0, ctx, day)
    r32 = tw32.predict(feasible_u, x0, ctx, day)
    assert r32.states.dtype == torch.float32
    torch.testing.assert_close(r32.total_cost.double(), r64.total_cost, rtol=1e-4, atol=1e-2)
    assert STATES[X["peak_grid_kw"]] == "peak_grid_kw"
    assert D_U == feasible_u.shape[1]


def test_set_params_keeps_float64_precision(spec: PlantSpec) -> None:
    """Regression: set_params went through float32 and changed the twin version."""
    from veritwin.twin.versioning import twin_version

    p = TwinParams.from_spec(spec).replace(cop_scale=0.912345678, base_load_bias_kw=-3.21234567,
                                           eir_ft_c4=0.000171, rate_m3=40.000123456789)
    tw = TwinModel(spec)
    tw.set_params(p)
    q = tw.to_params()
    for name in TwinParams.names():            # only the exp(log(x)) round trip remains
        assert getattr(q, name) == pytest.approx(getattr(p, name), rel=1e-15, abs=1e-300), name
    assert q == TwinModel(spec, p).to_params()   # identical to the constructor path
    assert tw.version() == twin_version(p, spec=spec) == TwinModel(spec, p).version()
    assert float(tw.lin_params["base_load_bias_kw"].detach()) == p.base_load_bias_kw   # exact


def test_tes_soc_st_matches_soc_and_has_balance_gradient(
        twin: TwinModel, spec: PlantSpec, feasible_u: np.ndarray, day: DayContext,
        ctx: np.ndarray, x0: np.ndarray) -> None:
    u = feasible_u.copy()
    u[:16, A["q_ch_kw"]] = 700.0                       # rate-limited charging, tank fills up
    ut = torch.tensor(u[None], requires_grad=True)
    r = twin.rollout(ut, x0, ctx, day)
    st = r.outputs["tes_soc_st"]
    torch.testing.assert_close(st.detach(), r.states[:, 1:, X["tes_soc"]].detach(),
                               rtol=0.0, atol=0.0)
    k = spec.time.dt_h / spec.storage.capacity_kwh_th
    soc = r.states[0, :, X["tes_soc"]].detach()
    assert float(soc[7]) < 1.0 and float(r.outputs["q_spill_kw"][0, 8].detach()) > 500.0  # full at 8
    st[0, 6].backward(retain_graph=True)
    g = ut.grad[0, :, A["q_ch_kw"]].clone()
    # before the tank fills: d soc_st[6] / d q_ch[j] = dt / capacity for j <= 6 (also where
    # the charge rate limit binds), 0 after
    torch.testing.assert_close(g[:7], torch.full((7,), k, dtype=g.dtype))
    assert bool((ut.grad[0, 7:] == 0).all())
    # full and spilling from step 8: each full clamp restarts the balance, so soc_st[12]
    # depends only on step 12's own action
    ut.grad = None
    st[0, 12].backward()
    assert bool((ut.grad[0, :12] == 0).all()) and bool((ut.grad[0, 13:] == 0).all())
    assert float(ut.grad[0, 12, A["q_ch_kw"]]) == pytest.approx(k)


def test_battery_zero_export_interlock(twin: TwinModel, spec: PlantSpec, feasible_u: np.ndarray,
                                       day: DayContext, ctx: np.ndarray, x0: np.ndarray) -> None:
    """Regression: the twin discharged the full command past the site load and booked the
    remainder as export; the plant limits discharge to max(load - pv_avail, 0) (PV first)."""
    u = feasible_u.copy()
    u[:, A["p_bat_kw"]] = -spec.battery.p_max_kw       # discharge hard all day
    ctx4 = ctx.copy()
    ctx4[:, C["pv_avail_kw"]] *= 4.0                   # midday PV surplus: no room at all
    ut = torch.tensor(u[None], requires_grad=True)
    r = twin.rollout(ut, x0, ctx4, day)
    o = {k: _np(v) for k, v in r.outputs.items()}
    p_load = o["p_base_kw"] + o["p_machines_kw"] + o["p_chiller_kw"] + o["p_aux_kw"]
    room = np.maximum(p_load - o["pv_avail_kw"], 0.0)[0]
    np.testing.assert_allclose(o["p_bat_kw"][0], np.maximum(-spec.battery.p_max_kw, -room))
    assert (o["p_export_kw"] == 0).all()
    limited = room < spec.battery.p_max_kw
    assert limited.sum() > 10 and (room == 0).any()    # night load and midday PV surplus
    dt, b = spec.time.dt_h, spec.battery
    d_soc = np.diff(_np(r.states[0, :, X["bat_soc"]]))
    np.testing.assert_allclose(d_soc, o["p_bat_kw"][0] * dt / b.eff_discharge / b.capacity_kwh)
    # the command gets no gradient where the interlock binds, full gradient where it does not
    r.outputs["p_bat_kw"].sum().backward()
    g = ut.grad[0, :, A["p_bat_kw"]].numpy()
    assert (g[limited] == 0).all() and (g[~limited] == 1).all()


def test_battery_soc_matches_plant_beyond_load(spec: PlantSpec, day: DayContext,
                                               ctx: np.ndarray, feasible_u: np.ndarray) -> None:
    """Twin battery SOC follows PythonPlant through a discharge command larger than the load."""
    from veritwin.plant.emulator import PythonPlant

    u = feasible_u.copy()
    u[88:92, A["p_bat_kw"]] = -250.0                   # night: site load ~150-160 kW, no PV
    plant = PythonPlant(spec, sensor_noise=False)
    plant.reset(day, 0)
    xs, p_bat = [], []
    for t in range(92):
        if t == 88:
            xs.append(plant.state_vector(measured=False))
        p_bat.append(plant.step(u[t]).applied[A["p_bat_kw"]])
    soc_plant = plant.state_vector(measured=False)[X["bat_soc"]]
    assert max(p_bat[88:]) > -200.0                    # the plant's interlock did bind
    tw = TwinModel(spec)
    r = tw.rollout(torch.tensor(u[None]), None, ctx, day, start=88, x_start=xs[0])
    soc_twin = float(r.states[0, 92, X["bat_soc"]].detach())
    assert abs(soc_twin - soc_plant) < 2e-3            # was ~0.2 before the interlock
    np.testing.assert_allclose(_np(r.outputs["p_bat_kw"])[0, 88:92], p_bat[88:], rtol=0.02)
