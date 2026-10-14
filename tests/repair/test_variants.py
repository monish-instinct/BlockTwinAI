"""B4-B6 repair baselines on the same inputs as M6, with honest step_evals."""

from __future__ import annotations

import numpy as np
import pytest

from tests.repair.helpers import CountingTwin, StubProposer
from veritwin.repair import (
    RepairOutcome,
    full_regeneration,
    global_projection,
    make_repairer,
    rejection_only,
)
from veritwin.repair.variants import VARIANTS


@pytest.fixture
def counting(spec) -> CountingTwin:
    return CountingTwin(spec)


@pytest.mark.parametrize("start", [0, 24])
def test_all_variants_same_inputs_honest_evals(counting, spec, good_u, bad_u, x0, ctx, day,
                                               start) -> None:
    twin = counting
    full = twin.predict(bad_u[None], x0, ctx, day)
    x_start = full.states[0, start].numpy()
    shared = twin.predict(bad_u[None], None, ctx, day, start=start, x_start=x_start)
    T = bad_u.shape[0]
    outs: dict[str, RepairOutcome] = {}
    for kind in VARIANTS:
        prop = StubProposer(spec, good_u, noise_frac=0.02)
        kw = {"seed": 1} if kind in ("inpaint", "regeneration") else {}
        rep = make_repairer(kind, twin, spec, proposer=prop, **kw)
        twin.counted = 0
        out = rep.repair(bad_u, day, x_start, ctx, start=start, prefix_result=shared)
        assert isinstance(out, RepairOutcome)
        # every twin step the method ran is counted; the shared initial rating is not
        assert out.step_evals == twin.counted, kind
        assert not out.initially_feasible
        np.testing.assert_array_equal(out.u[:start], bad_u[:start])
        # the reported feasibility is the twin's verdict on the returned plan
        chk = twin.predict(out.u[None], None, ctx, day, start=start, x_start=x_start)
        assert bool(chk.feasible()[0]) == out.feasible, kind
        outs[kind] = out

    assert outs["rejection"].step_evals == 0 and not outs["rejection"].feasible
    np.testing.assert_array_equal(outs["rejection"].u, bad_u)
    assert outs["qp"].feasible and outs["global"].feasible
    # global projection re-simulates the whole remaining day every round
    for rec in outs["global"].history:
        assert rec["resim_start"] == start and rec["resim_step_evals"] == T - start
    # ours re-simulates only suffixes
    for rec in outs["qp"].history:
        assert rec["resim_step_evals"] < T - start
    # regeneration rates whole drafts from start
    for rec in outs["regeneration"].history:
        assert rec["resim_step_evals"] == rec["n_drafts"] * (T - start)


def test_rejection_counts_initial_rating_without_prefix(twin, spec, bad_u, good_u, x0, ctx,
                                                        day) -> None:
    out = rejection_only(twin, spec).repair(bad_u, day, x0, ctx)
    assert not out.feasible and out.step_evals == bad_u.shape[0]
    ok = rejection_only(twin, spec).repair(good_u, day, x0, ctx)
    assert ok.feasible and ok.initially_feasible


def test_regeneration_respects_max_draws(counting, spec, good_u, bad_u, x0, ctx, day) -> None:
    # a proposer that only ever returns the broken plan: never feasible, budget exhausted
    prop = StubProposer(spec, bad_u, noise_frac=0.0)
    rep = full_regeneration(counting, spec, prop, max_draws=10, batch=4)
    counting.counted = 0
    out = rep.repair(bad_u, day, x0, ctx)
    T = bad_u.shape[0]
    assert not out.feasible
    assert sum(r["n_drafts"] for r in out.history) == 10
    assert out.step_evals == counting.counted == T + 10 * T  # initial rating + 10 drafts


def test_global_projection_changes_more_entries(twin, spec, bad_u, x0, ctx, day) -> None:
    ours = make_repairer("qp", twin, spec).repair(bad_u, day, x0, ctx)
    glob = global_projection(twin, spec).repair(bad_u, day, x0, ctx)
    assert ours.feasible and glob.feasible
    n_ours = int((np.abs(ours.u - bad_u) > 1e-9).sum())
    n_glob = int((np.abs(glob.u - bad_u) > 1e-9).sum())
    assert n_ours <= 24 * ours.rounds_used
    assert n_glob > n_ours


def test_make_repairer_rejects_unknown(twin, spec) -> None:
    with pytest.raises(ValueError):
        make_repairer("magic", twin, spec)
    with pytest.raises(ValueError):
        make_repairer("regeneration", twin, spec)


class _DrawRecorder(StubProposer):
    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.seeds: list[int] = []
        self.draws: list[np.ndarray] = []

    def propose(self, *a, seed: int = 0, **k):
        out = super().propose(*a, seed=seed, **k)
        self.seeds.append(seed)
        self.draws.append(out.copy())
        return out


def test_regeneration_draws_independent_per_call(spec, good_u, bad_u, x0, ctx, day) -> None:
    """Two repair() calls must not get the same redraws, nor replay the proposal seed 0."""
    from veritwin.twin.model import TwinModel

    twin = TwinModel(spec)
    prop = _DrawRecorder(spec, bad_u, noise_frac=0.001)  # drafts stay infeasible: all batches
    rep = full_regeneration(twin, spec, prop, max_draws=4, batch=4)
    rep.repair(bad_u, day, x0, ctx, start=0)
    rep.repair(bad_u, day, x0, ctx, start=0)
    assert len(prop.draws) == 2
    assert prop.seeds[0] != prop.seeds[1]
    assert not np.allclose(prop.draws[0], prop.draws[1])
    # the candidates themselves: N plans proposed with the default seed 0
    cands = prop.propose(day, x0, 8, seed=0)
    for d in prop.draws[:2]:
        assert not np.allclose(d, cands[: len(d)])
    # explicit per-candidate seed reproduces its stream
    rep.repair(bad_u, day, x0, ctx, start=0, seed=0)
    np.testing.assert_array_equal(prop.draws[-1], prop.draws[0])


def test_variants_accept_seed_kwarg(spec, good_u, bad_u, x0, ctx, day) -> None:
    from veritwin.twin.model import TwinModel

    twin = TwinModel(spec)
    for kind in VARIANTS:
        rep = make_repairer(kind, twin, spec, proposer=StubProposer(spec, good_u),
                            **({"rounds": 1} if kind in ("qp", "inpaint", "global") else {}))
        out = rep.repair(bad_u, day, x0, ctx, start=0, seed=5)
        assert isinstance(out, RepairOutcome)


def test_history_violation_ignored_by_every_method(twin, spec, good_u, x0, ctx, day) -> None:
    """A violation in executed history (steps < start) is unrepairable and never counts.

    With a full-day prefix_result every method must agree with the x_start-anchored rating.
    """
    from veritwin.schema import A

    start = 24
    u = good_u.copy()
    u[4:6, A["t_chws_c"]] = 30.0  # outside t_chws bounds, in the history
    full = twin.predict(u[None], x0, ctx, day)
    assert not bool(full.feasible()[0])
    xs = full.states[0, start].numpy()
    ref = twin.predict(u[None], None, ctx, day, start=start, x_start=xs)
    assert bool(ref.feasible()[0])
    for kind in VARIANTS:
        prop = StubProposer(spec, good_u, noise_frac=0.02)
        rep = make_repairer(kind, twin, spec, proposer=prop)
        for xa in (None, xs):
            out = rep.repair(u, day, xa, ctx, start=start, prefix_result=full)
            assert out.feasible and out.initially_feasible, kind
            assert out.rounds_used == 0 and out.step_evals == 0, kind
            np.testing.assert_array_equal(out.u, u)
