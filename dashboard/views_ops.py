"""Operational pages: Overview, Plan (committed plan and margins), Repair."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import charts as Ch
from dashboard import data as D
from dashboard.audit import setpoints_from_package

ACTION_LABELS = {
    "q_ch_kw": "chiller cooling command (kW_th)",
    "t_chws_c": "chilled-water setpoint (degC)",
    "p_bat_kw": "battery power (kW, + charge)",
    "run_m1": "run m1", "run_m2": "run m2", "run_m3": "run m3",
}


def _schema() -> tuple[tuple[str, ...], tuple[str, ...]]:
    from veritwin.schema import ACTIONS, STATES

    return ACTIONS, STATES


@st.cache_resource(show_spinner=False)
def _spec() -> Any:
    from veritwin.spec import load_spec

    return load_spec()


def fmt(v: Any, nd: int = 0, unit: str = "") -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "-"
    if not np.isfinite(f):
        return "-"
    s = f"{f:,.{nd}f}"
    return f"{s} {unit}".strip()


def badge(ok: bool | None, yes: str = "PASS", no: str = "FAIL") -> str:
    if ok is None:
        return '<span class="vt-badge vt-info">n/a</span>'
    return (f'<span class="vt-badge vt-pass">{yes}</span>' if ok
            else f'<span class="vt-badge vt-fail">{no}</span>')


def short(h: Any, n: int = 10) -> str:
    s = str(h)
    return s[: n + 2] + "..." if len(s) > n + 2 else s


def _plan_label(pkg: dict) -> str:
    sig = "signed" if pkg.get("signature") else "PENDING"
    return (f"{pkg.get('date', '?')}  start {int(pkg.get('start_step', 0)):02d}"
            f"  rev {pkg.get('revision', 0)}  [{sig}]  {short(pkg.get('plan_id', ''), 8)}")


def _report(pkg: dict) -> dict:
    import json

    rep = pkg.get("report")
    try:
        return json.loads(rep) if isinstance(rep, str) else (rep or {})
    except ValueError:
        return {}


def telemetry_for_date(tel: pd.DataFrame | None, date: str, step_minutes: int = 15
                       ) -> pd.DataFrame | None:
    """Rows of ``tel`` whose step (end-of-step stamp minus one step) falls on ``date``,
    indexed by the step number 0..T-1."""
    if tel is None or tel.empty or not isinstance(tel.index, pd.DatetimeIndex):
        return None
    start = tel.index - pd.Timedelta(minutes=step_minutes)
    sel = tel[np.asarray(start.strftime("%Y-%m-%d") == str(date))]
    if sel.empty:
        return None
    sel = sel.copy()
    if "t" in sel.columns:
        sel.index = pd.to_numeric(sel["t"], errors="coerce").fillna(-1).astype(int)
    else:
        sel.index = np.arange(len(sel))
    return sel[~sel.index.duplicated()]


# ---- Overview -----------------------------------------------------------------------------------


def page_overview(rd: D.RunData, runs: dict[str, Path]) -> None:
    spec = _spec()
    st.title("Plant overview")
    meta = rd.run_meta or {}
    ctrl = meta.get("controller_choice") or meta.get("controller") or "?"
    st.markdown(
        f'<div class="vt-sub">Run <b>{html.escape(rd.name)}</b> - controller '
        f'<b>{html.escape(str(ctrl))}</b> - weather '
        f'{html.escape(str(meta.get("weather", "?")))} - site {html.escape(spec.site.name)} '
        f'({spec.chillers.count} chillers, {spec.storage.capacity_kwh_th:,.0f} kWh_th tank, '
        f'{spec.battery.capacity_kwh:,.0f} kWh battery, {spec.pv.capacity_kwp:,.0f} kWp PV)'
        f'</div>', unsafe_allow_html=True)

    k = D.run_kpis(rd.days)
    base_k: dict[str, float] = {}
    others = [lab for lab, p in runs.items() if p != rd.path]
    with st.sidebar:
        cmp = st.selectbox("Compare KPIs against", ["(none)", *others], key="cmp_run")
    if cmp != "(none)":
        _, bdays = D.load_summary(runs[cmp])
        base_k = D.run_kpis(bdays)

    if k:
        n = max(k.get("n_days", 1), 1)
        bn = max(base_k.get("n_days", 1), 1)

        def delta(key: str, per_day: bool = False, nd: int = 0) -> str | None:
            if key not in base_k or key not in k:
                return None
            a = k[key] / (n if per_day else 1)
            b = base_k[key] / (bn if per_day else 1)
            if b == 0:
                return None
            return f"{(a - b) / abs(b) * 100:+.1f} %"

        c = st.columns(6)
        c[0].metric("Cost per day (INR)", fmt(k.get("total_inr", np.nan) / n, 0),
                    delta("total_inr", True), delta_color="inverse")
        c[1].metric("Grid kWh / unit", fmt(k.get("grid_kwh_per_unit"), 3),
                    delta("grid_kwh_per_unit"), delta_color="inverse")
        c[2].metric("Peak demand (kW)", fmt(k.get("peak_kw"), 0), delta("peak_kw"),
                    delta_color="inverse")
        c[3].metric("Grid energy / day (kWh)", fmt(k.get("grid_kwh", np.nan) / n, 0),
                    delta("grid_kwh", True), delta_color="inverse")
        c[4].metric("CO2 / day (kg)", fmt(k.get("co2_kg", np.nan) / n, 0),
                    delta("co2_kg", True), delta_color="inverse")
        c[5].metric("Quota days met", f"{int(k.get('quota_days_met', 0))} / {int(n)}")
        extra = []
        if "plant_violation_steps" in k:
            extra.append(f"plant-side constraint violations: {int(k['plant_violation_steps'])}"
                         " steps")
        if rd.gate_log and isinstance(rd.gate_log.get("stats"), dict):
            gs = rd.gate_log["stats"]
            extra.append(f"gate: {gs.get('loads_ok', '?')}/{gs.get('loads', '?')} plans loaded, "
                         f"{gs.get('dispatches_plan', '?')} setpoints dispatched from verified "
                         f"plans, {gs.get('dispatches_safe', '?')} from the safe schedule, "
                         f"{gs.get('alarms', '?')} alarms")
        if extra:
            st.caption(" - ".join(extra))
        if cmp != "(none)" and not base_k:
            st.caption(f"'{cmp}' has no daily summary to compare against.")
    else:
        st.info("This run has no daily summary (daily_summary.json / .csv).")

    tel = rd.telemetry
    if tel is not None and not tel.empty:
        st.subheader("Plant time series")
        dates = sorted({str(d) for d in (tel.index - pd.Timedelta(minutes=15)).date})
        if len(dates) > 1:
            choice = st.select_slider("Days shown", options=["all", *dates], value="all",
                                      key="ov_day")
            if choice != "all":
                sel = np.asarray((tel.index - pd.Timedelta(minutes=15)).strftime("%Y-%m-%d")
                                 == choice)
                tel = tel[sel]
        tel = tel.copy()
        if {"p_chiller1_kw", "p_chiller2_kw"} <= set(tel.columns):
            tel["p_chillers_kw"] = tel["p_chiller1_kw"] + tel["p_chiller2_kw"]
        if {"p_m1_kw", "p_m2_kw", "p_m3_kw"} <= set(tel.columns):
            tel["p_machines_kw"] = tel["p_m1_kw"] + tel["p_m2_kw"] + tel["p_m3_kw"]
        left, right = st.columns(2)
        with left:
            st.markdown("**Electric power**")
            st.altair_chart(Ch.time_lines(
                tel, ["p_grid_kw", "p_pv_kw", "p_machines_kw", "p_chillers_kw", "p_bat_kw"],
                ["grid import", "PV used", "machines", "chillers", "battery (+charge)"],
                "kW", [Ch.C_PLAN, Ch.C_PV, Ch.C_GREY, "#0891b2", Ch.C_ALT]),
                width="stretch")
        with right:
            st.markdown("**Storage state of charge**")
            st.altair_chart(Ch.time_lines(tel, ["tes_soc", "bat_soc"],
                                          ["cold-storage tank", "battery"], "fraction",
                                          ["#0891b2", Ch.C_ALT]), width="stretch")
        left, right = st.columns(2)
        with left:
            st.markdown("**Cooling (kW_th)**")
            st.altair_chart(Ch.time_lines(tel, ["q_load_kw", "q_ch_kw", "q_tes_kw", "q_unmet_kw"],
                                          ["cooling load", "chiller output",
                                           "tank (+charging)", "unmet"],
                                          "kW_th", [Ch.C_MEAS, Ch.C_PLAN, "#0891b2", Ch.C_BAD]),
                            width="stretch")
        with right:
            st.markdown("**Production (cumulative units today)**")
            st.altair_chart(Ch.time_lines(tel, ["units_m1", "units_m2", "units_m3"],
                                          ["m1", "m2", "m3"], "units"),
                            width="stretch")
    else:
        st.info("No telemetry.parquet in this run, so no time series to show.")

    if rd.days is not None and not rd.days.empty:
        st.subheader("Per-day summary")
        cols = [c for c in ["date", "total_inr", "energy_inr", "demand_inr", "grid_kwh",
                            "grid_kwh_per_unit", "peak_kw", "co2_kg", "units_total",
                            "all_quotas_met", "unmet_cooling_kwh_th", "plant_violation_steps",
                            "out_of_band_steps", "monitor_n_out_of_band", "plans",
                            "plans_fallback", "plans_refused", "replans_scheduled",
                            "replans_drift", "replans", "recalibrations",
                            "steps_dispatched_plan", "steps_dispatched_safe"]
                if c in rd.days.columns]
        st.dataframe(rd.days[cols] if cols else rd.days, hide_index=True,
                     width="stretch")

    table = D.all_runs_table(runs)
    if len(table) > 1:
        st.subheader("All runs side by side")
        st.dataframe(table.style.format({"cost INR/day": "{:,.0f}", "kWh/unit": "{:.3f}",
                                         "INR/unit": "{:.2f}", "peak kW": "{:,.0f}",
                                         "CO2 kg/day": "{:,.0f}"}, na_rep="-"),
                     hide_index=True, width="stretch")
    if rd.figures:
        with st.expander(f"Figures saved with this run ({len(rd.figures)})"):
            cols = st.columns(2)
            for i, f in enumerate(rd.figures):
                cols[i % 2].image(str(f), caption=f.name, width="stretch")


# ---- Plan -----------------------------------------------------------------------------------


def select_package(rd: D.RunData, key: str) -> dict | None:
    if not rd.packages:
        return None
    order = sorted(range(len(rd.packages)), key=lambda i: (
        str(rd.packages[i].get("date")), int(rd.packages[i].get("start_step", 0)),
        int(rd.packages[i].get("revision", 0))))
    labels = [_plan_label(rd.packages[i]) for i in order]
    choice = st.selectbox("Committed plan", labels, index=len(labels) - 1, key=key)
    return rd.packages[order[labels.index(choice)]]


def page_plan(rd: D.RunData, runs: dict[str, Path]) -> None:
    spec = _spec()
    _, STATES = _schema()
    st.title("Chosen plan")
    pkg = select_package(rd, "plan_sel")
    bundle = rd.bundle
    if pkg is None and bundle is None:
        st.info("This run has no plan packages (plans/*.json) or plan bundle. Closed-loop runs "
                "with the ledger write them; the sidebar can build a demo run that has one.")
        return
    if pkg is not None:
        start, u, xhat, band = setpoints_from_package(pkg)
        report = _report(pkg)
        date = str(pkg.get("date"))
        decision = pkg.get("decision") or {}
    else:
        start = int(bundle.get("start_step", 0))
        u = np.asarray(bundle["u"], dtype=float)[start:]
        xs = np.asarray(bundle["states"], dtype=float)
        xhat = xs[start + 1:] if len(xs) == u.shape[0] + start + 1 else xs[start:]
        band = np.zeros((len(u), 3))
        report = bundle.get("report") or {}
        date = str(bundle.get("date"))
        decision = {}

    status = "signed" if (pkg or {}).get("signature") else "pending approval"
    c = st.columns(6)
    c[0].metric("In force from", _clock(start), date, delta_color="off", delta_arrow="off")
    c[1].metric("Committed steps", f"{len(u)}", f"steps {start}..{start + len(u) - 1}",
                delta_color="off", delta_arrow="off")
    c[2].metric("Predicted cost (INR)", fmt(report.get("total_cost_inr"), 0))
    c[3].metric("Twin verdict", "feasible" if report.get("feasible") else "INFEASIBLE")
    c[4].metric("Min slack (norm.)", fmt(report.get("min_slack"), 3))
    c[5].metric("Approval", f"{decision.get('status', status)}")
    if pkg is not None:
        st.markdown(f'Plan id <span class="vt-hash">{html.escape(str(pkg.get("plan_id")))}'
                    '</span>',
                    unsafe_allow_html=True)
    if decision.get("reasons"):
        st.caption("Approval policy notes: " + ", ".join(decision["reasons"]))
    rec = next((r for r in rd.plan_records if pkg is not None
                and str(r.get("plan_id", "")).lower() == str(pkg.get("plan_id", "")).lower()),
               None)
    stats = (rec or {}).get("stats") or (bundle or {}).get("stats") or {}
    if stats.get("n") is not None:
        st.markdown(
            f"Planner: **{stats.get('n')}** generated candidates, "
            f"**{stats.get('feasible_before_repair', '-')}** feasible as generated, "
            f"**{stats.get('repaired', '-')}** repaired "
            f"({stats.get('repaired_feasible', '-')} made feasible), "
            f"**{stats.get('feasible_after_repair', '-')}** feasible after repair; selected "
            f"source `{stats.get('selected_source', (rec or {}).get('source', '?'))}`, "
            f"{fmt(stats.get('step_evals'), 0)} twin step evaluations, "
            f"{fmt((stats.get('timings_s') or {}).get('total'), 1, 's')}.")
    if rd.plan_records:
        with st.expander(f"All planning decisions in this run ({len(rd.plan_records)})"):
            keys = ["date", "t", "reason", "source", "fallback", "feasible", "min_slack",
                    "total_cost_inr", "approval", "committed", "loaded", "gate_reason"]
            df = pd.DataFrame([{k: r.get(k) for k in keys} | {
                "feasible before/after repair": "{}/{}".format(
                    (r.get("stats") or {}).get("feasible_before_repair", "-"),
                    (r.get("stats") or {}).get("feasible_after_repair", "-")),
                "plan id": short(r.get("plan_id", ""), 8)} for r in rd.plan_records])
            st.dataframe(df, hide_index=True, width="stretch")

    st.subheader("Setpoints (as committed, 1/1000 fixed point)")
    left, right = st.columns(2)
    with left:
        st.altair_chart(Ch.step_lines({"chiller cooling command": u[:, 0]}, y_title="kW_th",
                                      start=start, colors=[Ch.C_PLAN]), width="stretch")
        st.altair_chart(Ch.step_lines({"battery power (+ charge)": u[:, 2]}, y_title="kW",
                                      start=start, colors=[Ch.C_ALT]), width="stretch")
    with right:
        st.altair_chart(Ch.step_lines({"chilled-water setpoint": u[:, 1]}, y_title="degC",
                                      start=start, colors=["#0891b2"]), width="stretch")
        st.altair_chart(Ch.step_lines({"m1": u[:, 3], "m2": u[:, 4], "m3": u[:, 5]},
                                      y_title="run fraction", start=start), width="stretch")

    st.subheader("Constraint margins of the committed plan")
    st.caption("Normalised margins from the twin report hashed into the plan root: g <= 0 is "
               "satisfied, 1.0 is one meaningful unit of violation.")
    left, right = st.columns([3, 2])
    with left:
        bar = Ch.margins_bar(report)
        if bar is not None:
            st.altair_chart(bar, width="stretch")
        else:
            st.info("The report carries no per-constraint margins.")
    with right:
        cons = report.get("constraints") or {}
        if cons:
            df = pd.DataFrame([{"constraint": k, "max margin": v.get("max_margin"),
                                "at step": v.get("argmax_step"),
                                "violating steps": v.get("n_violating_steps")}
                               for k, v in cons.items()])
            st.dataframe(df.sort_values("max margin", ascending=False, na_position="last"),
                         hide_index=True, width="stretch", height=360)
    if bundle is not None and "margins" in bundle and "constraint_names" in bundle and (
            pkg is None or str(bundle.get("plan_id", "")).lower()
            == str(pkg.get("plan_id", "")).lower()):
        g = np.asarray(bundle["margins"], dtype=float)
        names = list(bundle["constraint_names"])
        rc = (report.get("constraints") or {})
        keep = [k for k, n in enumerate(names) if not (rc.get(n) or {}).get("action_bound")
                and (rc.get(n) or {}).get("kind", "step") != "terminal"]
        peak = np.nanmax(np.where(np.isfinite(g), g, -np.inf), axis=0)
        tight = sorted(keep, key=lambda k: -peak[k])[:4]
        if tight:
            st.markdown("**Per-step margins of the tightest state/output constraints** "
                        "(clipped at -2)")
            st.altair_chart(Ch.step_lines({names[k]: np.clip(g[:, k], -2.0, None)
                                           for k in tight},
                                          y_title="normalised margin (<= 0 ok)",
                                          interpolate="linear", height=220), width="stretch")

    st.subheader("Plan vs actual")
    T = int(spec.time.horizon_steps)
    same_day = [p for p in rd.packages if str(p.get("date")) == date]
    stitched = False
    if len(same_day) > 1:
        stitched = st.toggle("Whole day: stitch every plan that was in force", value=True,
                             key="pva_stitch",
                             help="Each step is compared with the prediction of the latest "
                                  "plan loaded by the gate before it (re-plans every few hours "
                                  "and on drift).")
    if stitched:
        x_ref, b_ref, g_ref, _ = stitched_reference(same_day, rd.plan_records, T)
        lo = 0
        st.caption(f"{len(same_day)} plans on {date}; plan switches at "
                   + ", ".join(_clock(int(p.get('start_step', 0))) for p in
                               sorted(same_day, key=lambda p: int(p.get('start_step', 0)))))
    else:
        lo = start
        x_ref, b_ref = xhat, band
        gh = report.get("p_grid_hat_kw")
        g_ref = (np.asarray(gh, dtype=float)[start:start + len(u)]
                 if gh is not None and len(gh) >= start + len(u) else None)
    tel = telemetry_for_date(rd.telemetry, date, spec.time.step_minutes)
    steps = np.arange(lo, lo + len(x_ref))
    if tel is None:
        st.info("No telemetry for this plan's date, so only the committed predictions are shown.")

    def meas(col: str) -> np.ndarray | None:
        if tel is None or col not in tel.columns:
            return None
        return tel[col].reindex(steps).to_numpy(dtype=float)

    i_tes, i_bat = STATES.index("tes_soc"), STATES.index("bat_soc")
    left, right = st.columns(2)
    with left:
        st.markdown("**Tank state of charge**: committed prediction +/- band vs measured")
        st.altair_chart(Ch.band_chart(x_ref[:, i_tes], b_ref[:, 1], meas("tes_soc"),
                                      y_title="fraction", start=lo), width="stretch")
    with right:
        st.markdown("**Battery state of charge**")
        st.altair_chart(Ch.band_chart(x_ref[:, i_bat], b_ref[:, 2], meas("bat_soc"),
                                      y_title="fraction", start=lo), width="stretch")
    if g_ref is not None and np.isfinite(g_ref).any():
        st.markdown("**Grid import**: committed prediction (bound to the root via the REPORT "
                    "leaf) +/- band vs measured")
        st.altair_chart(Ch.band_chart(g_ref, b_ref[:, 0], meas("p_grid_kw"), y_title="kW",
                                      start=lo), width="stretch")
    if tel is not None:
        out = 0
        for col, k, b in (("tes_soc", i_tes, 1), ("bat_soc", i_bat, 2)):
            m = meas(col)
            if m is not None:
                out += int(np.nansum(np.abs(m - x_ref[:, k]) > b_ref[:, b] + 1e-9))
        st.caption(f"Red points: measured value outside the committed band ({out} SOC "
                   "step-values). Out-of-band steps are attested hourly and trigger drift "
                   "handling after 3 in a row.")


def stitched_reference(packages: list[dict], records: list[dict], T: int
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Full-day committed reference: for each step, the prediction of the latest plan (by
    start step, then revision) that starts at or before it and was loaded by the gate
    (when the run says so). Returns xhat [T, D_X], band [T, 3], grid kW [T] (NaN where no
    plan applies) and the index of the owning package per step (-1 = none)."""
    _, STATES = _schema()
    loaded = {str(r.get("plan_id", "")).lower(): bool(r.get("loaded", True)) for r in records}
    pk = [p for p in packages if loaded.get(str(p.get("plan_id", "")).lower(), True)]
    pk.sort(key=lambda p: (int(p.get("start_step", 0)), int(p.get("revision", 0))))
    x = np.full((T, len(STATES)), np.nan)
    b = np.full((T, 3), np.nan)
    g = np.full(T, np.nan)
    owner = np.full(T, -1)
    for i, p in enumerate(pk):
        s0, u, xh, bd = setpoints_from_package(p)
        n = min(len(u), T - s0)
        x[s0:s0 + n], b[s0:s0 + n], owner[s0:s0 + n] = xh[:n], bd[:n], i
        gh = _report(p).get("p_grid_hat_kw")
        if gh is not None and len(gh) >= s0 + n:
            g[s0:s0 + n] = np.asarray(gh, dtype=float)[s0:s0 + n]
    return x, b, g, owner


# ---- Repair ---------------------------------------------------------------------------------

_STATE_OF = {  # violated constraint -> (state name, spec bound getter)
    "tes_soc_min": ("tes_soc", lambda s: s.storage.soc_min),
    "tes_soc_max": ("tes_soc", lambda s: s.storage.soc_max),
    "bat_soc_min": ("bat_soc", lambda s: s.battery.soc_min),
    "bat_soc_max": ("bat_soc", lambda s: s.battery.soc_max),
}


def _clock(t: int) -> str:
    return f"{int(t) // 4:02d}:{int(t) % 4 * 15:02d}"


def _planner_repair_stats(rd: D.RunData) -> None:
    """Candidates feasible before / after repair over every planning call of a runner run."""
    rows = [r for r in rd.plan_records if isinstance(r.get("stats"), dict)
            and r["stats"].get("n") is not None]
    if not rows:
        return
    df = pd.DataFrame([{
        "date": r.get("date"), "time": _clock(int(r.get("t", 0))),
        "reason": r.get("reason"),
        "candidates": r["stats"].get("n"),
        "feasible as generated": r["stats"].get("feasible_before_repair"),
        "repaired": r["stats"].get("repaired"),
        "made feasible": r["stats"].get("repaired_feasible"),
        "feasible after repair": r["stats"].get("feasible_after_repair"),
        "selected": r["stats"].get("selected_source"),
        "step evals": r["stats"].get("step_evals"),
    } for r in rows])
    num = lambda c: pd.to_numeric(df[c], errors="coerce").sum()
    c = st.columns(4)
    c[0].metric("Planning calls in this run", len(df))
    c[1].metric("Candidates feasible as generated", f"{int(num('feasible as generated'))}",
                f"of {int(num('candidates'))}", delta_color="off", delta_arrow="off")
    c[2].metric("Made feasible by repair", f"{int(num('made feasible'))}",
                f"of {int(num('repaired'))} repaired", delta_color="off", delta_arrow="off")
    c[3].metric("Plans from the generator", f"{int((df['selected'] == 'generator').sum())}",
                f"of {len(df)}", delta_color="off", delta_arrow="off")
    with st.expander("Per planning call"):
        st.dataframe(df, hide_index=True, width="stretch")
    st.divider()


def page_repair(rd: D.RunData, runs: dict[str, Path]) -> None:
    spec = _spec()
    ACTIONS, STATES = _schema()
    st.title("Attribution-guided bounded repair")
    _planner_repair_stats(rd)
    rep = rd.repair
    if rep is None:
        demo = D.DEMO_DIR
        if D.is_run_dir(demo) and (demo / "repair.json").is_file():
            rep = D.read_json(demo / "repair.json")
            st.caption("This run has no repair record; showing the live-built demo run's.")
    if rep is None:
        st.info("No repair record found (repair.json). Build the demo run from the sidebar to "
                "compute one: a violating plan is attributed and repaired by the real M5/M6 "
                "code.")
        return
    st.markdown(
        "A candidate plan that the twin rates **infeasible** is not thrown away. VeriTwin finds "
        "the *earliest* violated constraint, attributes it to the few (step, action) entries "
        "that caused it (gradient of the margin through the differentiable twin), and solves a "
        "small QP that moves **only those entries**, then re-simulates only from the first "
        "changed step (suffix re-simulation).")
    if rep.get("description"):
        st.caption("Scenario: " + str(rep["description"]))

    u_bad = np.asarray(rep["u_violating"], dtype=float)
    u_fix = np.asarray(rep["u_repaired"], dtype=float)
    bad, fixed = rep.get("violating") or {}, rep.get("repaired") or {}
    atts = rep.get("attributions") or []
    out = rep.get("outcome") or {}
    hist = out.get("history") or []
    a0 = atts[0] if atts else {}
    t_star = a0.get("t_star")
    cons = a0.get("constraint")
    steps = sorted({int(s) for a in atts for s in a.get("steps", [])})
    entries = {(int(t), int(a)) for x in atts for t, a in x.get("entries", [])}
    T = u_bad.shape[0]
    changed = np.argwhere(np.abs(u_fix - u_bad) > 1e-9)
    resim = sum(int(h.get("resim_step_evals", 0)) for h in hist)
    full = int(rep.get("full_day_step_evals", T)) * max(len(hist), 1)

    c = st.columns(6)
    c[0].metric("First violation at", _clock(t_star) if t_star is not None else "-",
                cons, delta_color="off", delta_arrow="off")
    c[1].metric("Entries attributed", f"{len(entries)}",
                f"of {T * len(ACTIONS)} ({len(entries) / (T * len(ACTIONS)) * 100:.1f} %)",
                delta_color="off", delta_arrow="off")
    c[2].metric("Entries changed", f"{len(changed)}")
    c[3].metric("Re-simulated steps", f"{resim}", f"vs {full} for a full re-run",
                delta_color="off", delta_arrow="off")
    c[4].metric("Repair rounds", f"{out.get('rounds_used', '-')}")
    c[5].metric("Repaired plan", "feasible" if out.get("feasible") else "still infeasible")
    rb, rf = bad.get("report") or {}, fixed.get("report") or {}
    st.caption(
        f"Predicted cost {fmt(rb.get('total_cost_inr'), 0, 'INR')} -> "
        f"{fmt(rf.get('total_cost_inr'), 0, 'INR')}; max margin {fmt(rb.get('max_margin'), 3)} "
        f"-> {fmt(rf.get('max_margin'), 3)}; twin step evaluations {out.get('step_evals', '-')} "
        f"(of which Jacobian {out.get('jac_step_evals', '-')}); wall time "
        f"{fmt(out.get('wall_time_s'), 1, 's')}.")

    st.subheader("1. The violation and the attributed steps")
    names = bad.get("constraint_names") or []
    if cons in _STATE_OF and bad.get("states") is not None:
        sname, bound = _STATE_OF[cons]
        k = STATES.index(sname)
        xs_b = np.asarray(bad["states"], dtype=float)[1:, k]
        xs_f = np.asarray(fixed["states"], dtype=float)[1:, k]
        st.altair_chart(Ch.repair_overlay(xs_b, xs_f, steps=steps, y_title=f"{sname} (fraction)",
                                          bound=float(bound(spec)), t_star=t_star),
                        width="stretch")
        st.caption(f"Dashed line: the {cons} bound. Shaded: the steps the attribution selected "
                   f"(rho = share of total score kept, budget <= 24 entries). Vertical red line: t*.")
    if cons in names:
        k = names.index(cons)
        gb = np.asarray(bad["margins"], dtype=float)[:, k]
        gf = np.asarray(fixed["margins"], dtype=float)[:, k]
        st.altair_chart(Ch.repair_overlay(gb, gf, steps=steps,
                                          y_title=f"{cons} margin (<= 0 ok)", bound=0.0,
                                          t_star=t_star, height=200), width="stretch")

    st.subheader("2. What the repair changed")
    acts = sorted({int(a) for _, a in changed}) or sorted({a for _, a in entries})
    if acts:
        cols = st.columns(min(len(acts), 2))
        for i, a in enumerate(acts):
            with cols[i % len(cols)]:
                st.altair_chart(Ch.repair_overlay(u_bad[:, a], u_fix[:, a], steps=steps,
                                                  y_title=ACTION_LABELS.get(ACTIONS[a], ACTIONS[a]),
                                                  height=220), width="stretch")
    if len(changed):
        df = pd.DataFrame([{"step": int(t), "time": _clock(t), "action": ACTIONS[a],
                            "violating plan": u_bad[t, a], "repaired plan": u_fix[t, a],
                            "change": u_fix[t, a] - u_bad[t, a]} for t, a in changed])
        with st.expander(f"All {len(df)} changed entries"):
            st.dataframe(df.style.format({"violating plan": "{:.2f}", "repaired plan": "{:.2f}",
                                          "change": "{:+.2f}"}), hide_index=True,
                         width="stretch")

    if a0.get("scores") is not None and steps:
        st.subheader("3. Attribution scores")
        sc = np.asarray(a0["scores"], dtype=float)
        lo = max(0, min(steps) - 4)
        hi = min(T - 1, int(t_star if t_star is not None else max(steps)) + 2)
        st.altair_chart(Ch.score_heatmap(sc, list(ACTIONS), entries, lo, hi), width="stretch")
        st.caption("|d g(t*) / d u| through the twin. Red outlines: the masked entries the QP was "
                   "allowed to move; everything else stayed fixed. Scores are zero after t* "
                   "(causality).")

    if rb.get("constraints") and rf.get("constraints"):
        st.subheader("4. Constraint report before and after")
        rows = []
        for name, e in rb["constraints"].items():
            f = rf["constraints"].get(name, {})
            rows.append({"constraint": name, "before: max margin": e.get("max_margin"),
                         "before: violating steps": e.get("n_violating_steps"),
                         "after: max margin": f.get("max_margin"),
                         "after: violating steps": f.get("n_violating_steps")})
        df = pd.DataFrame(rows)

        def _hl(row: pd.Series) -> list[str]:
            bad = (row["before: violating steps"] or 0) > 0
            return ["background-color: rgba(220,38,38,0.18)" if bad else ""] * len(row)

        st.dataframe(df.style.apply(_hl, axis=1).format(precision=3, na_rep="-"),
                     hide_index=True, width="stretch")
