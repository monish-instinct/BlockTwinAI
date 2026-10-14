"""Rollout acceptance tests: causality (1), suffix re-simulation (2), speed (3), costs (4)
and the measured-state start `x_start=` (Amendment 7)."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from tests.twin.plans import random_plans
from veritwin.context.tariff import TariffModel
from veritwin.schema import A, DayContext, X
from veritwin.spec import PlantSpec
from veritwin.twin.model import RolloutResult, TwinModel


def _max_diff(a: RolloutResult, b: RolloutResult, s: int = 0) -> float:
    """Largest absolute difference of states, outputs, margins and costs from step s on."""
    d = [(a.states[:, s:] - b.states[:, s:]).abs().max(),
         (a.margins[:, s:] - b.margins[:, s:]).abs().max(),
         (a.demand_cost - b.demand_cost).abs().max()]
    d += [(a.outputs[k][:, s:] - b.outputs[k][:, s:]).abs().max() for k in a.outputs]
    if s == 0:
        d += [(a.total_cost - b.total_cost).abs().max()]
    return float(torch.stack(d).max())


# ---- acceptance 1: causality -----------------------------------------------------------------
def test_tes_soc_min_gradient_is_causal(twin: TwinModel, feasible_u: np.ndarray,
                                        day: DayContext, ctx: np.ndarray, x0: np.ndarray) -> None:
    u = feasible_u.copy()
    u[30:, A["q_ch_kw"]] = 0.0              # chillers off from 07:30: the tank over-discharges
    ut = torch.tensor(u[None], requires_grad=True)
    r = twin.rollout(ut, x0, ctx, day)
    g = r.margin("tes_soc_min")[0]
    t_star = int(torch.nonzero(g > 0)[0])
    assert 30 <= t_star < 95
    g[t_star].backward()
    grad = ut.grad[0]
    grad_q = grad[:, A["q_ch_kw"]]
    assert bool((grad_q[:t_star] != 0).all())          # every earlier step matters ...
    assert bool((grad_q[30:t_star] != 0).all())        # ... including chiller-off steps
    assert bool((grad_q[:t_star] < 0).all())           # more cooling earlier lowers the margin
    assert bool((grad[t_star + 1:] == 0).all())         # nothing after t* (all actions)
    # gradients do not leak between candidates in a batch
    ub = torch.tensor(np.stack([u, feasible_u]), requires_grad=True)
    rb = twin.rollout(ub, x0, ctx, day)
    rb.margin("tes_soc_min")[0, t_star].backward()
    assert bool((ub.grad[1] == 0).all())
    torch.testing.assert_close(ub.grad[0], grad)


def _first_violation_grad(twin: TwinModel, u: np.ndarray, x: np.ndarray, ctx: np.ndarray,
                          day: DayContext, name: str) -> tuple[int, torch.Tensor]:
    ut = torch.tensor(u[None], requires_grad=True)
    g = twin.rollout(ut, x, ctx, day).margin(name)[0]
    t_star = int(torch.nonzero(g > 0)[0])
    g[t_star].backward()
    assert ut.grad is not None
    return t_star, ut.grad[0]


@pytest.mark.parametrize("soc0", [0.40, 0.50, 0.60])
def test_tes_soc_max_gradient_is_causal_when_rate_limited(
        twin: TwinModel, spec: PlantSpec, feasible_u: np.ndarray, day: DayContext,
        ctx: np.ndarray, x0: np.ndarray, soc0: float) -> None:
    """Regression: night charging above max_charge gave the overcharge margin zero gradient."""
    u = feasible_u.copy()
    u[:16, A["q_ch_kw"]] = 700.0                       # q_tes_req > 500 kW_th = max charge
    x = x0.copy()
    x[X["tes_soc"]] = soc0
    full = twin.predict(u, x, ctx, day)
    assert float(full.outputs["q_tes_req_kw"][0, :16].min()) > spec.storage.max_charge_kw_th
    t_star, grad = _first_violation_grad(twin, u, x, ctx, day, "tes_soc_max")
    assert t_star < 16
    grad_q = grad[:, A["q_ch_kw"]]
    assert bool((grad_q[: t_star + 1] > 0).all())      # less cooling earlier lowers the margin
    assert bool((grad[t_star + 1:] == 0).all())         # causal: nothing after t*
    assert float(grad.abs().sum()) > 0


def test_tes_soc_max_gradient_through_full_clamp(twin: TwinModel, feasible_u: np.ndarray,
                                                 day: DayContext, ctx: np.ndarray,
                                                 x0: np.ndarray) -> None:
    """One step carries the SOC past 1.0 (below the rate limit): that step's margin keeps its
    gradient, but the clamp erases its effect on later steps (the ST balance restarts)."""
    u = feasible_u.copy()
    x = x0.copy()
    x[X["tes_soc"]] = 0.946
    q_load = twin.predict(u, x, ctx, day).outputs["q_load_kw"][0, 0].item()
    u[0, A["q_ch_kw"]] = q_load + 480.0                # 480 kW_th < 500 max charge
    r = twin.predict(u, x, ctx, day)
    assert float(r.outputs["q_spill_kw"][0, 0]) > 0    # s_flow > 1: the [0, 1] clamp binds
    t_star, grad = _first_violation_grad(twin, u, x, ctx, day, "tes_soc_max")
    assert t_star == 0
    assert float(grad[0, A["q_ch_kw"]]) > 0 and bool((grad[1:] == 0).all())
    # every later step keeps the tank full and spills: the margin at step 5 depends only on
    # step 5's own action (the clamps at steps 0..4 erased everything before)
    u[1:8, A["q_ch_kw"]] += 30.0
    r2 = twin.predict(u, x, ctx, day)
    assert bool((r2.outputs["q_spill_kw"][0, :8] > 0).all())
    t2, grad2 = _first_violation_grad(twin, u, x, ctx, day, "tes_soc_max")
    assert t2 == 0 and float(grad2[0, A["q_ch_kw"]]) > 0
    ut = torch.tensor(u[None], requires_grad=True)
    twin.rollout(ut, x, ctx, day).margin("tes_soc_max")[0, 5].backward()
    assert float(r2.margin("tes_soc_max")[0, 5]) > 0
    assert bool((ut.grad[0, :5] == 0).all()) and bool((ut.grad[0, 6:] == 0).all())
    assert float(ut.grad[0, 5, A["q_ch_kw"]]) > 0


@pytest.mark.parametrize("side", ["full", "empty"])
def test_soc_gradient_skips_steps_erased_by_clamp(twin: TwinModel, feasible_u: np.ndarray,
                                                  day: DayContext, ctx: np.ndarray,
                                                  x0: np.ndarray, side: str) -> None:
    """Regression: actions before a strictly binding full/empty clamp got credit for a later
    SOC violation although re-simulating shows they cannot change it."""
    u = feasible_u.copy()
    x = x0.copy()
    if side == "full":       # tank pinned full (spilling) at steps 2-7, then chillers off
        x[X["tes_soc"]] = 0.9
        u[0:8, A["q_ch_kw"]] += 400.0
        u[8:, A["q_ch_kw"]] = 0.0
        name, lost, sign, lo, hi = "tes_soc_min", "q_spill_kw", -1.0, 0, 8
    else:                    # tank pinned empty (unmet) in 30-45, then heavy charging
        x[X["tes_soc"]] = 0.2
        u[30:46, A["q_ch_kw"]] = 0.0
        u[46:, A["q_ch_kw"]] += 250.0
        name, lost, sign, lo, hi = "tes_soc_max", "q_unmet_kw", 1.0, 30, 46
    r = twin.predict(u, x, ctx, day)
    pinned = r.outputs[lost][0, lo:hi] > 1.0
    assert int(pinned.sum()) >= 3                      # the clamp binds strictly there
    last = lo + int(torch.nonzero(pinned)[-1])         # last clamp step
    first = lo + int(torch.nonzero(pinned)[0])
    t_star, grad = _first_violation_grad(twin, u, x, ctx, day, name)
    assert t_star > last + 1
    gq = grad[:, A["q_ch_kw"]]
    assert bool((grad[: last + 1] == 0).all())        # erased by the clamp: no credit
    # causal and right-signed after it (0 only where q_ch exceeds the chillers' capacity)
    assert bool((sign * gq[last + 1: t_star + 1] >= 0).all())
    assert float(sign * gq[last + 1]) > 0 and float(sign * gq[t_star]) > 0
    assert bool((grad[t_star + 1:] == 0).all())
    # the zero credit is right: re-simulating with a changed erased action changes nothing
    u2 = u.copy()
    u2[first, A["q_ch_kw"]] -= sign * 50.0
    m1 = float(r.margin(name)[0, t_star])
    m2 = float(twin.predict(u2, x, ctx, day).margin(name)[0, t_star])
    assert m1 == pytest.approx(m2, abs=1e-12)


def test_quota_gradient_reaches_idle_steps(twin: TwinModel, feasible_u: np.ndarray,
                                           day: DayContext, ctx: np.ndarray,
                                           x0: np.ndarray) -> None:
    u = feasible_u.copy()
    u[:, A["run_m1"]] = 0.0
    u[:40, A["run_m1"]] = 1.0                          # 600 of 900 units
    ut = torch.tensor(u[None], requires_grad=True)
    r = twin.rollout(ut, x0, ctx, day)
    d = day.deadline_step["m1"]
    g = r.margin("production_quota")[0, d - 1]
    assert float(g.detach()) > 0
    g.backward()
    gr = ut.grad[0, :, A["run_m1"]]
    assert bool((gr[:d] < 0).all())                    # idle steps (run = 0) included
    assert bool((gr[d:] == 0).all())


# ---- acceptance 2: suffix re-simulation --------------------------------------------------------
@pytest.mark.parametrize("s", [1, 17, 48, 95])
def test_suffix_rollout_matches_full(twin: TwinModel, spec: PlantSpec, day: DayContext,
                                     ctx: np.ndarray, x0: np.ndarray, s: int) -> None:
    u = random_plans(spec, 6, seed=10)
    full = twin.predict(u, x0, ctx, day)
    u2 = u.copy()
    u2[:, s:] = random_plans(spec, 6, seed=11)[:, s:]   # repair changes only steps >= s
    full2 = twin.predict(u2, x0, ctx, day)
    suf = twin.predict(u2, x0, ctx, day, start=s, prefix=full)
    assert _max_diff(suf, full2) <= 1e-10
    assert suf.step_evals == 6 * (96 - s) and full2.step_evals == 6 * 96
    assert suf.start == s
    np.testing.assert_array_equal(suf.active, full2.active)
    assert suf.report(3) == full2.report(3) | {"start_step": s}


def test_suffix_rollout_feasible_plan_chain(twin: TwinModel, feasible_u: np.ndarray,
                                            day: DayContext, ctx: np.ndarray,
                                            x0: np.ndarray) -> None:
    """Repeated repairs: each suffix result serves as the prefix of the next one."""
    u = feasible_u[None].copy()
    res = twin.predict(u, x0, ctx, day)
    evals = res.step_evals
    for s, dq in ((20, 30.0), (45, -25.0), (70, 15.0)):
        u = u.copy()
        u[:, s:, A["q_ch_kw"]] += dq
        res = twin.predict(u, x0, ctx, day, start=s, prefix=res)
        evals += res.step_evals
        assert _max_diff(res, twin.predict(u, x0, ctx, day)) <= 1e-10
    assert evals == 96 + 76 + 51 + 26


def test_suffix_prefix_broadcast_and_gradients(twin: TwinModel, spec: PlantSpec,
                                               day: DayContext, ctx: np.ndarray,
                                               x0: np.ndarray) -> None:
    base = random_plans(spec, 1, seed=12)
    s = 40
    prefix = twin.rollout(torch.tensor(base, requires_grad=True), x0, ctx, day)
    u = np.repeat(base, 4, axis=0)
    u[:, s:] = random_plans(spec, 4, seed=13)[:, s:]
    ut = torch.tensor(u, requires_grad=True)
    suf = twin.rollout(ut, x0, ctx, day, start=s, prefix=prefix)
    assert _max_diff(suf.detach(), twin.predict(u, x0, ctx, day)) <= 1e-10
    (suf.total_cost.sum() + torch.relu(suf.margins).sum()).backward()
    assert bool((ut.grad[:, :s] == 0).all())           # the prefix is fixed (detached)
    assert float(ut.grad[:, s:].abs().sum()) > 0
    with pytest.raises(ValueError):
        twin.rollout(u, x0, ctx, day, start=s, prefix=twin.predict(u[:2], x0, ctx, day))


def test_suffix_rejects_mismatched_prefix(twin: TwinModel, feasible_u: np.ndarray,
                                         day: DayContext, ctx: np.ndarray,
                                         x0: np.ndarray) -> None:
    """Regression: a prefix that does not cover the steps before start was silently accepted."""
    full = twin.predict(feasible_u, x0, ctx, day)
    r40 = twin.predict(feasible_u, None, ctx, day, start=40, x_start=full.states[0, 40])
    assert full.valid_from == 0 and r40.valid_from == 40
    with pytest.raises(ValueError, match="measured state"):
        twin.predict(feasible_u, None, ctx, day, start=20, prefix=r40)
    # resuming at or after the measured start is fine and exact
    r60 = twin.predict(feasible_u, None, ctx, day, start=60, prefix=r40)
    assert r60.valid_from == 40
    assert _max_diff(r60, full, 60) <= 1e-10
    r40b = twin.predict(feasible_u, None, ctx, day, start=40, prefix=r40)
    assert _max_diff(r40b, full, 40) <= 1e-10
    # prefix actions must match u[:, valid_from:start]
    changed = feasible_u.copy()
    changed[10, A["q_ch_kw"]] += 50.0
    with pytest.raises(ValueError, match="differs"):
        twin.predict(changed, x0, ctx, day, start=30, prefix=full)
    changed_before = feasible_u.copy()
    changed_before[30, A["q_ch_kw"]] += 50.0          # steps before the measured start: ignored
    twin.predict(changed_before, None, ctx, day, start=60, prefix=r40)
    r5 = twin.predict(changed, None, ctx, day, start=5, x_start=full.states[0, 5])
    with pytest.raises(ValueError, match="differs"):      # step 10 lies after valid_from = 5
        twin.predict(feasible_u, None, ctx, day, start=60, prefix=r5)
    # opt-out keeps the old behaviour for callers that know what they do
    twin.predict(changed, x0, ctx, day, start=30, prefix=full, check_prefix=False)
    # the stored actions travel with select()
    assert full.u is not None and full.select(0).u.shape == (1, 96, feasible_u.shape[1])


# ---- Amendment 7: start from a measured state ----------------------------------------------------
@pytest.mark.parametrize("s", [1, 37, 95])
def test_x_start_equals_suffix_of_full_rollout(twin: TwinModel, spec: PlantSpec,
                                               day: DayContext, ctx: np.ndarray, x0: np.ndarray,
                                               s: int) -> None:
    u = random_plans(spec, 5, seed=14)
    full = twin.predict(u, x0, ctx, day)
    xs = full.states[:, s]
    r = twin.predict(u, None, ctx, day, start=s, x_start=xs)
    assert _max_diff(r, full, s) <= 1e-10
    assert r.step_evals == 5 * (96 - s)
    torch.testing.assert_close(r.states[:, :s + 1], xs[:, None].expand(5, s + 1, xs.shape[1]))
    assert all(bool((v[:, :s] == 0).all()) for v in r.outputs.values())
    assert bool((r.margins[:, :s] == 0).all())
    assert not r.active[:s].any() and (r.active[s:] == full.active[s:]).all()
    torch.testing.assert_close(r.energy_cost, full.outputs["cost_inr"][:, s:].sum(1))
    torch.testing.assert_close(r.demand_cost, full.demand_cost)          # peak carried in x
    torch.testing.assert_close(r.total_cost, r.outputs["cost_inr"].sum(1) + r.demand_cost)
    one = twin.predict(u[:1], None, ctx, day, start=s, x_start=xs[0].numpy())   # [D_X] input
    assert _max_diff(one, full.select(0), s) <= 1e-10


def test_x_start_keeps_quota_and_demand_charge(twin: TwinModel, spec: PlantSpec,
                                               feasible_u: np.ndarray, day: DayContext,
                                               ctx: np.ndarray, x0: np.ndarray) -> None:
    full = twin.predict(feasible_u, x0, ctx, day)
    grid = full.outputs["p_grid_kw"][0]
    s = int(torch.argmax(grid)) + 1                    # resume right after the day's peak step
    assert s < 88 and float(grid[:s].max()) > float(grid[s:].max())
    xs = full.states[0, s].clone()
    r = twin.predict(feasible_u, None, ctx, day, start=s, x_start=xs)
    assert r.report(0)["feasible"]
    k = r.constraint_names.index("production_quota")
    d = day.deadline_step["m1"]
    torch.testing.assert_close(r.margins[0, d - 1, k], full.margins[0, d - 1, k])
    torch.testing.assert_close(r.demand_cost, full.demand_cost)
    tariff = TariffModel(spec)
    assert float(r.demand_cost[0]) == pytest.approx(
        tariff.demand_charge_per_day(float(grid.max())), rel=1e-12)
    # without the carried counters the quota looks missed and the peak looks lower
    no_prod = xs.clone()
    no_prod[[X["prod_m1"], X["prod_m2"], X["prod_m3"]]] = 0.0
    r2 = twin.predict(feasible_u, None, ctx, day, start=s, x_start=no_prod)
    assert float(r2.margins[0, d - 1, k]) > 0 and not r2.report(0)["feasible"]
    no_peak = xs.clone()
    no_peak[X["peak_grid_kw"]] = 0.0
    r3 = twin.predict(feasible_u, None, ctx, day, start=s, x_start=no_peak)
    assert float(r3.demand_cost[0]) < float(full.demand_cost[0])
    torch.testing.assert_close(r3.energy_cost, r.energy_cost)


def test_quota_inactive_after_deadline(twin: TwinModel, feasible_u: np.ndarray,
                                       day: DayContext, ctx: np.ndarray, x0: np.ndarray) -> None:
    full = twin.predict(feasible_u, x0, ctx, day)
    s = 90                                             # after the 22:00 deadline
    r = twin.predict(feasible_u, None, ctx, day, start=s, x_start=full.states[0, s])
    k = r.constraint_names.index("production_quota")
    assert not r.active[:, k].any()
    assert r.report(0)["constraints"]["production_quota"]["max_margin"] is None


def test_mode_errors(twin: TwinModel, feasible_u: np.ndarray, day: DayContext,
                     ctx: np.ndarray, x0: np.ndarray) -> None:
    full = twin.predict(feasible_u, x0, ctx, day)
    with pytest.raises(ValueError, match="mutually exclusive"):
        twin.rollout(feasible_u, x0, ctx, day, start=5, prefix=full, x_start=x0)
    with pytest.raises(ValueError, match="start > 0"):
        twin.rollout(feasible_u, x0, ctx, day, start=5)
    for bad in (-1, 96):
        with pytest.raises(ValueError, match="start"):
            twin.rollout(feasible_u, x0, ctx, day, start=bad, x_start=x0)


# ---- acceptance 3: speed -----------------------------------------------------------------------
def test_rollout_and_backward_under_one_second(twin: TwinModel, spec: PlantSpec,
                                               day: DayContext, ctx: np.ndarray,
                                               x0: np.ndarray) -> None:
    u = torch.tensor(random_plans(spec, 64, seed=20), requires_grad=True)
    best = float("inf")
    for _ in range(5):
        u.grad = None
        t0 = time.perf_counter()
        r = twin.rollout(u, x0, ctx, day)
        (r.total_cost.sum() + torch.relu(r.margins).sum()).backward()
        best = min(best, time.perf_counter() - t0)
    assert r.step_evals == 64 * 96
    assert u.grad is not None and bool(torch.isfinite(u.grad).all())
    assert best < 1.0, f"N=64, T=96 rollout + backward took {best:.3f} s"
