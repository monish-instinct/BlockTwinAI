"""M6 bounded repair: QP and inpaint modes, masked/bounded changes, suffix re-simulation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.repair.helpers import CountingTwin, StubProposer
from veritwin.config_defaults import REPAIR_DELTA_FRAC
from veritwin.repair import BoundedRepair, RepairOutcome
from veritwin.repair.attribution import action_ranges
from veritwin.repair.repair import solve_step_qp
from veritwin.schema import A


def _union_mask(out: RepairOutcome) -> np.ndarray:
    m = np.zeros_like(out.u, dtype=bool)
    for a in out.attributions:
        m |= a.mask
    return m


def test_qp_one_round_repairs_over_discharge(twin, spec, bad_u, x0, ctx, day) -> None:
    rep = BoundedRepair(twin, spec, rounds=1, mode="qp")
    out = rep.repair(bad_u, day, x0, ctx, start=0)
    assert not out.initially_feasible
    assert out.feasible and out.rounds_used == 1
    att = out.attributions[0]
    du = out.u - bad_u
    changed = np.abs(du) > 1e-12
    assert changed.any()
    # only masked entries change, each by at most delta x range
    assert not (changed & ~att.mask).any()
    rng = action_ranges(spec)
    assert (np.abs(du) <= REPAIR_DELTA_FRAC * rng[None, :] + 1e-9).all()
    # the returned rating is the twin's rating of the returned plan
    check = twin.predict(out.u[None], x0, ctx, day)
    assert bool(check.feasible()[0])
    assert float(check.total_cost[0]) == pytest.approx(float(out.result.total_cost[0]))


def test_qp_default_rounds_feasible_and_bounded(twin, spec, bad_u, x0, ctx, day) -> None:
    out = BoundedRepair(twin, spec, mode="qp").repair(bad_u, day, x0, ctx, start=0)
    assert out.feasible
    du = np.abs(out.u - bad_u)
    assert not ((du > 1e-12) & ~_union_mask(out)).any()
    assert (du <= out.rounds_used * REPAIR_DELTA_FRAC * action_ranges(spec)[None] + 1e-9).all()


def test_each_round_resimulates_only_suffix(spec, bad_u, x0, ctx, day) -> None:
    twin = CountingTwin(spec)
    full = twin.predict(bad_u[None], x0, ctx, day)
    twin.counted = 0
    out = BoundedRepair(twin, spec, mode="qp").repair(bad_u, day, x0, ctx, start=0,
                                                      prefix_result=full)
    T = bad_u.shape[0]
    assert out.rounds_used >= 1
    for rec, att in zip(out.history, out.attributions, strict=True):
        s = int(att.steps.min())
        assert rec["resim_start"] == s
        assert rec["resim_step_evals"] == T - s
        assert rec["resim_step_evals"] < rec["full_resim_step_evals"] == T
    # honest accounting: every twin step the repair ran is counted, and nothing else
    assert out.step_evals == twin.counted
    # suffix result is exact: equals a full rollout of the repaired plan
    ref = twin.predict(out.u[None], x0, ctx, day)
    torch.testing.assert_close(out.result.margins, ref.margins, rtol=0, atol=1e-9)
    torch.testing.assert_close(out.result.states, ref.states, rtol=0, atol=1e-9)


def test_mid_day_start_keeps_history(twin, spec, bad_u, x0, ctx, day) -> None:
    start = 24
    full = twin.predict(bad_u[None], x0, ctx, day)
    x_start = full.states[0, start].numpy()
    out = BoundedRepair(twin, spec, mode="qp").repair(bad_u, day, x_start, ctx, start=start)
    np.testing.assert_array_equal(out.u[:start], bad_u[:start])
    assert out.feasible
    for rec in out.history:
        assert rec["resim_start"] >= start
        assert rec["resim_step_evals"] < rec["full_resim_step_evals"] == bad_u.shape[0] - start


def test_feasible_plan_is_untouched(twin, spec, good_u, x0, ctx, day) -> None:
    out = BoundedRepair(twin, spec).repair(good_u, day, x0, ctx)
    assert out.feasible and out.initially_feasible and out.rounds_used == 0
    np.testing.assert_array_equal(out.u, good_u)


def test_inpaint_mode_with_stub_proposer(spec, good_u, bad_u, x0, ctx, day) -> None:
    twin = CountingTwin(spec)
    prop = StubProposer(spec, good_u, noise_frac=0.03)
    rep = BoundedRepair(twin, spec, mode="inpaint", proposer=prop, n_inpaint=6, seed=5)
    out = rep.repair(bad_u, day, x0, ctx, start=0)
    assert out.rounds_used >= 1
    assert any(c["kind"] == "inpaint" for c in prop.calls)
    # inpainting only regenerates masked entries (the polish QP uses the same mask)
    du = np.abs(out.u - bad_u)
    assert not ((du > 1e-12) & ~_union_mask(out)).any()
    assert out.feasible  # QP polish finishes what the noisy drafts cannot
    assert out.step_evals == twin.counted
    for rec in out.history:
        assert rec["n_drafts"] == 6
        assert rec["resim_start"] < bad_u.shape[0]


def test_inpaint_needs_proposer(twin, spec) -> None:
    with pytest.raises(ValueError):
        BoundedRepair(twin, spec, mode="inpaint")


def test_solve_step_qp_minimal_change() -> None:
    # one row: g = 1 + 2 z0 + 0 z1 <= -0.1 -> z0 = -0.55, z1 untouched
    g = np.array([1.0])
    J = np.array([[2.0, 0.0]])
    du, info = solve_step_qp(g, J, np.array([-1.0, -1.0]), np.array([1.0, 1.0]),
                             np.ones(2), eps=0.1)
    np.testing.assert_allclose(du, [-0.55, 0.0], atol=1e-6)
    assert info["slack_used"] < 1e-6
    # bound too tight: slack absorbs the rest, change sits on the bound
    du, info = solve_step_qp(g, J, np.array([-0.2, -1.0]), np.array([0.2, 1.0]),
                             np.ones(2), eps=0.1)
    np.testing.assert_allclose(du[0], -0.2, atol=1e-6)
    assert info["slack_used"] > 0.5


@pytest.mark.parametrize("start", [0, 20])
def test_suffix_reuse_off_same_plan_more_evals(spec, bad_u, x0, ctx, day, start) -> None:
    """X6 'suffix reuse off': identical repair, every rollout from start, honest step_evals."""
    twin = CountingTwin(spec)
    full = twin.predict(bad_u[None], x0, ctx, day)
    x_start = full.states[0, start].numpy()
    shared = twin.predict(bad_u[None], None, ctx, day, start=start, x_start=x_start)
    T = bad_u.shape[0]
    outs = {}
    for reuse in (True, False):
        twin.counted = 0
        out = BoundedRepair(twin, spec, mode="qp", suffix_reuse=reuse).repair(
            bad_u, day, x_start, ctx, start=start, prefix_result=shared)
        assert out.step_evals == twin.counted
        outs[reuse] = out
    on, off = outs[True], outs[False]
    np.testing.assert_allclose(off.u, on.u, atol=1e-6)
    assert off.feasible == on.feasible and off.rounds_used == on.rounds_used
    for rec in off.history:
        assert rec["resim_start"] == start and rec["resim_step_evals"] == T - start
    assert any(r["resim_start"] > start for r in on.history)
    assert off.step_evals > on.step_evals
    assert off.jac_step_evals > on.jac_step_evals


def test_suffix_reuse_off_inpaint_counts(spec, good_u, bad_u, x0, ctx, day) -> None:
    twin = CountingTwin(spec)
    full = twin.predict(bad_u[None], x0, ctx, day)
    twin.counted = 0
    rep = BoundedRepair(twin, spec, mode="inpaint", suffix_reuse=False, n_inpaint=4,
                        proposer=StubProposer(spec, good_u, noise_frac=0.02))
    out = rep.repair(bad_u, day, x0, ctx, start=0, prefix_result=full)
    assert out.step_evals == twin.counted
    for rec in out.history:
        assert rec["resim_start"] == 0
        assert rec["inpaint_step_evals"] == rec["n_drafts"] * bad_u.shape[0]


def test_random_attribution_repair_runs(spec, bad_u, x0, ctx, day) -> None:
    twin = CountingTwin(spec)
    full = twin.predict(bad_u[None], x0, ctx, day)
    twin.counted = 0
    rep = BoundedRepair(twin, spec, mode="qp", method="random", seed=3)
    out = rep.repair(bad_u, day, x0, ctx, start=0, prefix_result=full, seed=0)
    assert out.step_evals == twin.counted
    assert all(a.method == "random" for a in out.attributions)
    du = np.abs(out.u - bad_u) > 1e-12
    m = np.zeros_like(du)
    for a in out.attributions:
        m |= a.mask
    assert not (du & ~m).any()
    again = BoundedRepair(twin, spec, mode="qp", method="random", seed=3).repair(
        bad_u, day, x0, ctx, start=0, prefix_result=full, seed=0)
    np.testing.assert_array_equal(again.u, out.u)


class _SeedRecorder(StubProposer):
    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.seeds: list[int] = []

    def inpaint(self, *a, seed: int = 0, **k):
        self.seeds.append(seed)
        return super().inpaint(*a, seed=seed, **k)


def test_inpaint_streams_differ_per_call(spec, good_u, bad_u, x0, ctx, day) -> None:
    twin = CountingTwin(spec)
    prop = _SeedRecorder(spec, good_u, noise_frac=0.02)
    rep = BoundedRepair(twin, spec, mode="inpaint", proposer=prop, rounds=1, polish=False)
    rep.repair(bad_u, day, x0, ctx, start=0)
    rep.repair(bad_u, day, x0, ctx, start=0)
    assert len(prop.seeds) == 2 and prop.seeds[0] != prop.seeds[1]
    assert all(s > 2**20 for s in prop.seeds)        # never a plain small proposal seed
    rep.repair(bad_u, day, x0, ctx, start=0, seed=0)  # explicit seed: reproducible stream
    assert prop.seeds[2] == prop.seeds[0]


# ---- prefix_result / x_start consistency (regressions) -------------------------------------
def test_mismatched_x_start_and_prefix_result_rejected(twin, spec, bad_u, x0, ctx, day) -> None:
    """A prefix_result whose state at start disagrees with x_start must not be trusted."""
    from veritwin.repair import make_repairer
    from veritwin.repair.variants import VARIANTS
    from veritwin.schema import X

    start = 24
    full = twin.predict(bad_u[None], x0, ctx, day)
    x_bad = full.states[0, start].numpy().copy()
    x_bad[X["tes_soc"]] *= 0.5
    for kind in VARIANTS:
        prop = StubProposer(spec, bad_u, noise_frac=0.02)
        rep = make_repairer(kind, twin, spec, proposer=prop)
        with pytest.raises(ValueError, match="x_start disagrees"):
            rep.repair(bad_u, day, x_bad, ctx, start=start, prefix_result=full)
    # a prefix_result of a different plan is rejected too
    other = twin.predict((bad_u + 0.0)[None] * 0.9, x0, ctx, day)
    with pytest.raises(ValueError, match="different plan"):
        BoundedRepair(twin, spec).repair(bad_u, day, None, ctx, start=start,
                                         prefix_result=other)
    # a prefix that started after `start` holds no state there
    late = twin.predict(bad_u[None], None, ctx, day, start=30,
                        x_start=full.states[0, 30].numpy())
    with pytest.raises(ValueError, match="no simulated state"):
        BoundedRepair(twin, spec).repair(bad_u, day, None, ctx, start=start,
                                         prefix_result=late)


def test_matching_x_start_and_full_prefix_accepted(twin, spec, bad_u, x0, ctx, day) -> None:
    """Full-day prefix + matching x_start gives the same repair as the x_start-anchored one."""
    start = 24
    full = twin.predict(bad_u[None], x0, ctx, day)
    xs = full.states[0, start].numpy()
    shared = twin.predict(bad_u[None], None, ctx, day, start=start, x_start=xs)
    a = BoundedRepair(twin, spec, mode="qp").repair(bad_u, day, xs, ctx, start=start,
                                                    prefix_result=full)
    b = BoundedRepair(twin, spec, mode="qp").repair(bad_u, day, xs, ctx, start=start,
                                                    prefix_result=shared)
    np.testing.assert_allclose(a.u, b.u, atol=1e-9)
    assert a.feasible == b.feasible and a.step_evals == b.step_evals
    assert float(a.result.total_cost[0]) == pytest.approx(float(b.result.total_cost[0]))
    # the verdict holds when re-rated from x_start
    check = twin.predict(a.u[None], None, ctx, day, start=start, x_start=xs)
    assert bool(check.feasible()[0]) == a.feasible


def test_anchor_at_matches_measured_start_rollout(twin, bad_u, x0, ctx, day) -> None:
    from veritwin.repair.repair import anchor_at

    start = 24
    full = twin.predict(bad_u[None], x0, ctx, day)
    anc = anchor_at(full, start)
    ref = twin.predict(bad_u[None], None, ctx, day, start=start,
                       x_start=full.states[0, start].numpy())
    assert anc.valid_from == start and anc.start == start
    np.testing.assert_array_equal(anc.active, ref.active)
    torch.testing.assert_close(anc.states, ref.states, rtol=0, atol=1e-9)
    torch.testing.assert_close(anc.margins, ref.margins, rtol=0, atol=1e-9)
    torch.testing.assert_close(anc.total_cost, ref.total_cost, rtol=1e-12, atol=1e-6)
    assert anchor_at(ref, start) is not None and anchor_at(full, 0).valid_from == 0


def test_quota_with_pinned_run_entries_repaired(twin, spec, late_u, x0, ctx, day) -> None:
    """Regression: the mask must not fill with run entries already at 1.0 (zero progress)."""
    out = BoundedRepair(twin, spec, mode="qp").repair(late_u, day, x0, ctx, start=0)
    assert not out.initially_feasible
    assert out.feasible and out.rounds_used == 1
    assert out.history[0]["constraint"] == "production_quota"


def test_qp_stops_when_no_entry_can_move(spec, late_u, x0, ctx, day) -> None:
    """Without the bound filter the QP cannot move the mask: stop, do not repeat the round."""
    twin = CountingTwin(spec)
    out = BoundedRepair(twin, spec, mode="qp", respect_bounds=False).repair(
        late_u, day, x0, ctx, start=0)
    assert not out.feasible
    assert out.rounds_used == 1 and len(out.history) == 1
    assert out.history[0]["stopped"] == "no progress"
    np.testing.assert_array_equal(out.u, late_u)
    assert out.step_evals == twin.counted


@pytest.mark.parametrize("mode", ["qp", "inpaint"])
@pytest.mark.parametrize("machines", [("m2",), ("m2", "m3")])
def test_out_of_window_run_repaired(mode, machines, twin, spec, good_u, x0, ctx, day) -> None:
    """Regression: a run fraction of 1e-3 outside the machine's window (point box [0, 0]) used
    to be blocked by the attribution, so qp stopped with 'no progress' and inpaint restored it.
    Two machines at the same step tie in machine_window's amax (only one gets a gradient)."""
    from tests.repair.helpers import out_of_window_plan

    _, hi = twin.constraints_for(day, good_u.shape[0]).action_bounds()
    u, step = out_of_window_plan(good_u, hi, machines)
    assert not bool(twin.predict(u[None], x0, ctx, day).feasible()[0])
    kw = {"proposer": StubProposer(spec, good_u)} if mode == "inpaint" else {}
    out = BoundedRepair(twin, spec, mode=mode, **kw).repair(u, day, x0, ctx, start=0)
    assert out.feasible
    assert out.history[0]["constraint"] == "machine_window"
    assert all("stopped" not in h for h in out.history)
    cols = [A[f"run_{m}"] for m in machines]
    np.testing.assert_array_equal(out.u[step, cols], 0.0)
