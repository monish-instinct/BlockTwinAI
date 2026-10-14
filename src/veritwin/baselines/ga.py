"""Genetic-algorithm planner (baseline B3, the method of paper P8) over the digital twin.

``GaPlanner(spec, twin, pop=64, generations=60, seed=0).plan(day, x0, start_step)`` searches a
coarse *hourly* parameterisation of the remaining day with pymoo's single-objective GA:

- decision vector: for every clock hour h that overlaps steps ``start_step..T-1`` one value per
  action (``schema.ACTIONS``: q_ch kW_th, t_chws degC, p_bat kW, three run fractions), i.e.
  ``6 x H`` variables, each inside the action's box (q_ch [0, count x capacity], t_chws
  [t_chws_min, t_chws_max], p_bat [-p_max, p_max], run [0, 1]);
- expansion: each hour's values are held for its 15-minute steps (4 per hour), then clipped to
  the per-step action box of the day (run fractions are forced to 0 outside each machine's
  allowed steps);
- fitness (minimised, INR): the twin's predicted total cost of the day (energy + demand charge)
  plus ``penalty_inr`` x the sum of the positive active normalised constraint margins over all
  steps (production quota, tank and battery SOC, grid limit, ramp, min-PLR, ...), plus the
  constant ``infeasible_inr`` (default 1e6 INR, far above any day's cost) for every plan the
  twin rates infeasible. This is Deb's feasibility rule in scalar form: every feasible plan
  beats every infeasible one, feasible plans are ranked by cost alone and infeasible ones by
  penalised cost. (Without the constant, missing the production quota by a hair is cheaper
  than meeting it.) The whole population is rated in one batched twin rollout from ``x0`` at
  ``start_step`` (no gradients).

The initial population holds the coarsened rule-based plan (B1) when ``seed_rule_based`` is True
(the default), plus uniform random individuals. This warm start is a documented deviation from
P8, whose GA starts from a random population: with a purely random start the 64 x 60 budget does
not find a plan meeting the production quotas on the reference days (the GA's best stays
infeasible). It is reported, not hidden: ``last_stats["seeded_rule_based"]`` says whether the
seed was used, ``last_stats["seed_fitness_inr"]`` is the seed's fitness and
``last_stats["improved_on_seed"]`` whether the GA's best beats it; pass ``seed_rule_based=False``
for the pure-P8 variant. The best individual's fitness per generation is kept in ``history``
(non-increasing, the GA is elitist), and the best plan's twin rating in ``last_result``.

`plan` returns the GA's own best plan, feasible or not, so B3's costs and plant-side violations
are the GA's. Only when ``fallback_rule_based=True`` (opt-in, never for the B3 baseline numbers)
does an infeasible best get replaced by the rule-based plan if the twin rates that feasible;
``last_stats["fallback"]`` records which plan was returned (``"none"`` | ``"rule_based"``) and
``last_stats["ga_feasible"]`` whether the GA's own best was feasible.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.problem import Problem

from veritwin.schema import D_U, D_X, A, DayContext
from veritwin.spec import PlantSpec
from veritwin.twin.model import RolloutResult, TwinModel

STEPS_PER_HOUR_DEFAULT = 4


def _box(spec: PlantSpec) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per-action bounds (lo [D_U], hi [D_U]) in physical units."""
    ch, bat = spec.chillers, spec.battery
    lo = np.zeros(D_U)
    hi = np.ones(D_U)
    hi[A["q_ch_kw"]] = ch.total_capacity_kw_th
    lo[A["t_chws_c"]], hi[A["t_chws_c"]] = ch.t_chws_min_c, ch.t_chws_max_c
    lo[A["p_bat_kw"]], hi[A["p_bat_kw"]] = -bat.p_max_kw, bat.p_max_kw
    return lo, hi


class _PlanProblem(Problem):
    """pymoo problem: hourly decision vectors -> penalised twin cost (vectorised)."""

    def __init__(self, planner: GaPlanner, day: DayContext, x0: NDArray[np.float64],
                 start: int, ctx: NDArray[np.float64]) -> None:
        self.planner, self.day, self.x0, self.start, self.ctx = planner, day, x0, start, ctx
        self.n_hours = planner.n_hours(start)
        lo, hi = _box(planner.spec)
        super().__init__(n_var=self.n_hours * D_U, n_obj=1, xl=np.tile(lo, self.n_hours),
                         xu=np.tile(hi, self.n_hours))
        self.evals = 0

    def _evaluate(self, x: NDArray[np.float64], out: dict[str, Any], *args: Any,
                  **kwargs: Any) -> None:
        u = self.planner.expand(np.atleast_2d(x), self.day, self.start)
        fit, res = self.planner.fitness(u, self.day, self.x0, self.start, self.ctx)
        self.evals += res.step_evals
        out["F"] = fit[:, None]


class GaPlanner:
    """GA over the twin (B3), a ``veritwin.interfaces.Controller``; see the module docstring.

    Args:
        spec: plant specification.
        twin: digital twin used as the fitness model.
        pop: population size.
        generations: number of generations.
        seed: random seed (same seed, same plan).
        penalty_inr: INR per unit of positive normalised constraint margin, summed over steps.
        infeasible_inr: constant INR added to the fitness of every infeasible plan (feasible
            first); keep it well above any day's total cost.
        fallback_rule_based: return the rule-based plan when the GA's best is infeasible and
            the rule-based plan is feasible (opt-in; off for B3 so its results are the GA's).
        seed_rule_based: put the coarsened rule-based plan into the initial population (a
            deviation from P8, reported in ``last_stats``; False gives the random-start GA).
        steps_per_hour: planning steps per gene block (4 x 15 min = 1 h).
    """

    def __init__(
        self,
        spec: PlantSpec,
        twin: TwinModel,
        *,
        pop: int = 64,
        generations: int = 60,
        seed: int = 0,
        penalty_inr: float = 2000.0,
        infeasible_inr: float = 1.0e6,
        seed_rule_based: bool = True,
        fallback_rule_based: bool = False,
        steps_per_hour: int = STEPS_PER_HOUR_DEFAULT,
    ) -> None:
        if pop < 2 or generations < 1:
            raise ValueError("need pop >= 2 and generations >= 1")
        self.spec, self.twin = spec, twin
        self.pop, self.generations, self.seed = int(pop), int(generations), int(seed)
        self.penalty_inr = float(penalty_inr)
        self.infeasible_inr = float(infeasible_inr)
        self.seed_rule_based = bool(seed_rule_based)
        self.fallback_rule_based = bool(fallback_rule_based)
        self.sph = int(steps_per_hour)
        self.horizon = int(spec.time.horizon_steps)
        self.history: list[float] = []
        self.last_result: RolloutResult | None = None
        self.last_fitness: float | None = None
        self.last_stats: dict[str, Any] = {}

    # ---- parameterisation -------------------------------------------------------------------------
    def n_hours(self, start: int) -> int:
        """Number of hourly gene blocks covering steps start..T-1."""
        return (self.horizon - 1) // self.sph - start // self.sph + 1

    def expand(self, genes: NDArray[np.float64], day: DayContext, start: int
               ) -> NDArray[np.float64]:
        """Hourly genes [P, H x D_U] -> full-day plans [P, T, D_U] (rows < start are zero).

        Each hour's values are held for its steps, then clipped to the day's action box.
        """
        g = np.asarray(genes, dtype=np.float64)
        p = g.shape[0]
        h0 = start // self.sph
        blocks = g.reshape(p, -1, D_U)
        steps = np.arange(start, self.horizon)
        u = np.zeros((p, self.horizon, D_U))
        u[:, start:] = blocks[:, steps // self.sph - h0]
        lo, hi = self.twin.constraints_for(day, self.horizon).action_bounds()
        u[:, start:] = np.clip(u[:, start:], lo[start:], hi[start:])
        return u

    def coarsen(self, u_tail: NDArray[np.float64], start: int) -> NDArray[np.float64]:
        """Plan for steps start..T-1 [T - start, D_U] -> hourly genes [H x D_U] (block means)."""
        h0 = start // self.sph
        steps = np.arange(start, self.horizon)
        blocks = np.zeros((self.n_hours(start), D_U))
        for b in range(blocks.shape[0]):
            sel = (steps // self.sph - h0) == b
            blocks[b] = u_tail[sel].mean(axis=0)
        lo, hi = _box(self.spec)
        return np.clip(blocks, lo, hi).reshape(-1)

    # ---- fitness ----------------------------------------------------------------------------------
    def fitness(self, u: NDArray[np.float64], day: DayContext, x0: NDArray[np.float64],
                start: int, ctx: NDArray[np.float64]) -> tuple[NDArray[np.float64], RolloutResult]:
        """Penalised cost [P] (INR) of plans u [P, T, D_U] and their twin rating.

        ``cost + penalty_inr x sum(positive margins) + infeasible_inr x [plan infeasible]``.
        """
        res = self.twin.predict(u, None, ctx, day, start=start, x_start=x0)
        g = res.margins
        act = torch.as_tensor(res.active, device=g.device) if res.active is not None else None
        viol = torch.relu(g)
        if act is not None:
            viol = torch.where(act.unsqueeze(0), viol, torch.zeros_like(viol))
        pen = viol.flatten(1).sum(dim=1)
        infeasible = (~res.feasible()).to(res.total_cost.dtype)
        fit = res.total_cost + self.penalty_inr * pen + self.infeasible_inr * infeasible
        return np.nan_to_num(fit.cpu().numpy().astype(np.float64), nan=1e12, posinf=1e12), res

    # ---- Controller ---------------------------------------------------------------------------------
    def _rule_based_tail(self, day: DayContext, x0: NDArray[np.float64], start: int
                         ) -> NDArray[np.float64]:
        """Rule-based (B1) plan for steps start..T-1 [T - start, D_U]."""
        from veritwin.baselines.rule_based import RuleBasedController

        return np.asarray(RuleBasedController(self.spec).plan(day, x0, start), dtype=np.float64)

    def _initial_population(self, problem: _PlanProblem, day: DayContext,
                            x0: NDArray[np.float64], start: int) -> NDArray[np.float64]:
        rng = np.random.default_rng(self.seed)
        xl, xu = problem.xl, problem.xu
        X0 = xl + rng.random((self.pop, problem.n_var)) * (xu - xl)
        if self.seed_rule_based:
            X0[0] = self.coarsen(self._rule_based_tail(day, x0, start), start)
        return X0

    def _seed_fitness(self, problem: _PlanProblem, X0: NDArray[np.float64], day: DayContext,
                      x0: NDArray[np.float64], start: int, ctx: NDArray[np.float64]
                      ) -> float | None:
        """Fitness (INR) of the rule-based seed individual (None when not seeded); its rollout
        is counted in ``problem.evals``."""
        if not self.seed_rule_based:
            return None
        fit, res = self.fitness(self.expand(X0[:1], day, start), day, x0, start, ctx)
        problem.evals += res.step_evals
        return float(fit[0])

    def plan(self, day: DayContext, x0: np.ndarray, start_step: int = 0) -> np.ndarray:
        """GA plan [T - start_step, D_U] for steps start_step..T-1 (physical units)."""
        t0 = time.perf_counter()
        start = int(start_step)
        if not 0 <= start < self.horizon:
            raise ValueError(f"start_step must be in [0, {self.horizon})")
        x = np.asarray(x0, dtype=np.float64).reshape(D_X)
        ctx = day.context_array("frame")
        problem = _PlanProblem(self, day, x, start, ctx)
        X0 = self._initial_population(problem, day, x, start)
        seed_fit = self._seed_fitness(problem, X0, day, x, start, ctx)
        algorithm = GA(pop_size=self.pop, sampling=X0, eliminate_duplicates=True)
        algorithm.setup(problem, termination=("n_gen", self.generations), seed=self.seed,
                        verbose=False)
        self.history = []
        while algorithm.has_next():
            algorithm.next()
            self.history.append(float(algorithm.opt[0].F[0]))
        best = np.asarray(algorithm.opt[0].X, dtype=np.float64)
        u = self.expand(best[None], day, start)
        fit, res = self.fitness(u, day, x, start, ctx)
        evals = int(problem.evals + res.step_evals)
        ga_feasible = bool(res.feasible()[0])
        self.last_fitness = float(fit[0])
        fallback = "none"
        if not ga_feasible and self.fallback_rule_based:
            ub = np.zeros_like(u)
            ub[0, start:] = self._rule_based_tail(day, x, start)
            fb_fit, fb_res = self.fitness(ub, day, x, start, ctx)
            evals += int(fb_res.step_evals)
            if bool(fb_res.feasible()[0]):
                u, res, fallback = ub, fb_res, "rule_based"
                self.last_fitness = float(fb_fit[0])
        self.last_result = res
        self.last_stats = {
            "step_evals": evals,
            "generations": len(self.history),
            "best_fitness_inr": float(fit[0]),
            "ga_feasible": ga_feasible,
            "fallback": fallback,
            "seeded_rule_based": self.seed_rule_based,
            "seed_fitness_inr": seed_fit,
            "improved_on_seed": None if seed_fit is None else bool(float(fit[0]) < seed_fit),
            "feasible": bool(res.feasible()[0]),
            "total_cost_inr": float(res.total_cost[0]),
            "wall_time_s": time.perf_counter() - t0,
        }
        return u[0, start:].copy()


__all__ = ["GaPlanner"]
