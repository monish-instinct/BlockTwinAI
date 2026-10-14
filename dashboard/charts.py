"""Altair chart builders for the dashboard (one consistent look across pages)."""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import altair as alt
import numpy as np
import pandas as pd

# Palette: muted, colour-blind-safe, consistent meaning across pages.
C_PLAN = "#2563eb"      # committed / repaired plan (blue)
C_MEAS = "#f59e0b"      # measured plant (amber)
C_BAD = "#dc2626"       # violation / tampered (red)
C_OK = "#16a34a"        # OK / feasible (green)
C_GREY = "#94a3b8"
C_PV = "#eab308"
C_ALT = "#7c3aed"
SERIES = [C_PLAN, C_MEAS, C_OK, C_ALT, C_BAD, "#0891b2", "#db2777", C_GREY]

HEIGHT = 260


def _hours(n: int, start: int = 0, dt_h: float = 0.25) -> np.ndarray:
    return (np.arange(n) + start) * dt_h


def hour_axis(title: str = "hour of day") -> alt.X:
    return alt.X("hour:Q", title=title, scale=alt.Scale(domain=[0, 24], nice=False),
                 axis=alt.Axis(values=list(range(0, 25, 3))))


def time_lines(df: pd.DataFrame, cols: Sequence[str], labels: Sequence[str] | None = None,
               y_title: str = "", colors: Sequence[str] | None = None,
               height: int = HEIGHT) -> alt.Chart:
    """Multi-series line chart over a DatetimeIndex (telemetry)."""
    labels = list(labels or cols)
    present = [(c, lab) for c, lab in zip(cols, labels, strict=True) if c in df.columns]
    data = pd.DataFrame({"time": df.index})
    for c, lab in present:
        data[lab] = pd.to_numeric(df[c], errors="coerce").to_numpy()
    long = data.melt("time", var_name="series", value_name="value")
    names = [lab for _, lab in present]
    pal = list(colors or SERIES)[: len(names)]
    return (alt.Chart(long).mark_line(strokeWidth=1.6)
            .encode(x=alt.X("time:T", title=None),
                    y=alt.Y("value:Q", title=y_title),
                    color=alt.Color("series:N", scale=alt.Scale(domain=names, range=pal),
                                    legend=alt.Legend(orient="top", title=None)),
                    tooltip=[alt.Tooltip("time:T", format="%d %b %H:%M"), "series:N",
                             alt.Tooltip("value:Q", format=",.2f")])
            .properties(height=height).interactive(bind_y=False))


def step_lines(series: dict[str, np.ndarray], *, y_title: str = "", start: int = 0,
               colors: Sequence[str] | None = None, dashed: Sequence[str] = (),
               height: int = HEIGHT, interpolate: str = "step-after") -> alt.Chart:
    """Lines over the 96 steps of a day (x = hour of day)."""
    frames = []
    for name, y in series.items():
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        frames.append(pd.DataFrame({"hour": _hours(len(y), start), "value": y, "series": name}))
    long = pd.concat(frames, ignore_index=True)
    names = list(series)
    pal = list(colors or SERIES)[: len(names)]
    dash = alt.condition(alt.FieldOneOfPredicate("series", list(dashed)),
                         alt.value([5, 3]), alt.value([1, 0])) if dashed else alt.value([1, 0])
    return (alt.Chart(long).mark_line(strokeWidth=2, interpolate=interpolate)
            .encode(x=hour_axis(), y=alt.Y("value:Q", title=y_title),
                    color=alt.Color("series:N", scale=alt.Scale(domain=names, range=pal),
                                    legend=alt.Legend(orient="top", title=None)),
                    strokeDash=dash,
                    tooltip=["series:N", alt.Tooltip("hour:Q", format=".2f"),
                             alt.Tooltip("value:Q", format=",.3f")])
            .properties(height=height))


def band_chart(pred: np.ndarray, band: np.ndarray, measured: np.ndarray | None, *,
               y_title: str, start: int = 0, height: int = HEIGHT,
               label_pred: str = "committed prediction",
               label_meas: str = "measured") -> alt.Chart:
    """Committed prediction with its +/- band (shaded) and the measured series."""
    h = _hours(len(pred), start)
    df = pd.DataFrame({"hour": h, "lo": pred - band, "hi": pred + band, "pred": pred})
    area = (alt.Chart(df).mark_area(opacity=0.18, color=C_PLAN)
            .encode(x=hour_axis(), y=alt.Y("lo:Q", title=y_title), y2="hi:Q"))
    layers: list[alt.Chart] = [area]
    lines = [pd.DataFrame({"hour": h, "value": pred, "series": label_pred})]
    if measured is not None:
        m = np.asarray(measured, dtype=np.float64)[: len(pred)]
        lines.append(pd.DataFrame({"hour": h[: len(m)], "value": m, "series": label_meas}))
        out = pd.DataFrame({"hour": h[: len(m)], "value": m,
                            "outside": np.abs(m - pred[: len(m)]) > band[: len(m)] + 1e-9})
        out = out[out["outside"]]
        if not out.empty:
            layers.append(alt.Chart(out).mark_point(color=C_BAD, filled=True, size=36)
                          .encode(x="hour:Q", y="value:Q",
                                  tooltip=[alt.Tooltip("hour:Q", format=".2f"), "value:Q"]))
    long = pd.concat(lines, ignore_index=True)
    names = list(dict.fromkeys(long["series"]))
    line = (alt.Chart(long).mark_line(strokeWidth=2)
            .encode(x="hour:Q", y="value:Q",
                    color=alt.Color("series:N", scale=alt.Scale(domain=names,
                                                                range=[C_PLAN, C_MEAS][:len(names)]),
                                    legend=alt.Legend(orient="top", title=None)),
                    tooltip=["series:N", alt.Tooltip("hour:Q", format=".2f"),
                             alt.Tooltip("value:Q", format=",.3f")]))
    layers.insert(1, line)
    return alt.layer(*layers).properties(height=height)


def margins_bar(report: dict, height: int | None = None) -> alt.Chart | None:
    """Horizontal bars of each constraint's max normalised margin (g <= 0 is satisfied)."""
    cons = (report or {}).get("constraints") or {}
    rows = []
    for name, e in cons.items():
        mm = e.get("max_margin")
        if mm is None:
            continue
        rows.append({"constraint": name, "max_margin": float(mm),
                     "violating_steps": int(e.get("n_violating_steps", 0)),
                     "status": "violated" if e.get("n_violating_steps", 0) else "satisfied",
                     "kind": "action bound" if e.get("action_bound") else "state / output"})
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values("max_margin", ascending=False)
    lo = min(-1.0, float(df["max_margin"].min()))
    hi = max(0.2, float(df["max_margin"].max()) * 1.1)
    bars = (alt.Chart(df).mark_bar(cornerRadiusEnd=3)
            .encode(y=alt.Y("constraint:N", sort=None, title=None),
                    x=alt.X("max_margin:Q", title="max normalised margin  (<= 0 satisfied)",
                            scale=alt.Scale(domain=[lo, hi], clamp=True)),
                    color=alt.Color("status:N", scale=alt.Scale(domain=["satisfied", "violated"],
                                                                range=[C_OK, C_BAD]),
                                    legend=alt.Legend(orient="top", title=None)),
                    tooltip=["constraint:N", alt.Tooltip("max_margin:Q", format=".4f"),
                             "violating_steps:Q", "kind:N"]))
    rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#334155").encode(x="x:Q")
    return alt.layer(bars, rule).properties(height=height or max(160, 22 * len(df)))


def repair_overlay(before: np.ndarray, after: np.ndarray, *, steps: Sequence[int],
                   y_title: str, bound: float | None = None, t_star: int | None = None,
                   labels: tuple[str, str] = ("violating plan", "repaired plan"),
                   height: int = HEIGHT) -> alt.Chart:
    """Before/after series with the attributed steps shaded, the violated bound and t*."""
    h = _hours(len(before))
    long = pd.concat([pd.DataFrame({"hour": h, "value": before, "series": labels[0]}),
                      pd.DataFrame({"hour": _hours(len(after)), "value": after,
                                    "series": labels[1]})], ignore_index=True)
    layers: list[alt.Chart] = []
    if len(steps):
        s = np.asarray(sorted(steps))
        # merge consecutive steps into spans
        spans, a = [], s[0]
        for prev, cur in itertools.pairwise(s):
            if cur != prev + 1:
                spans.append((a, prev))
                a = cur
        spans.append((a, s[-1]))
        sp = pd.DataFrame({"x0": [x * 0.25 for x, _ in spans],
                           "x1": [(y + 1) * 0.25 for _, y in spans],
                           "what": "attributed steps"})
        layers.append(alt.Chart(sp).mark_rect(opacity=0.15, color=C_ALT)
                      .encode(x="x0:Q", x2="x1:Q", tooltip=["what:N"]))
    layers.append(alt.Chart(long).mark_line(strokeWidth=2.2, interpolate="step-after")
                  .encode(x=hour_axis(), y=alt.Y("value:Q", title=y_title),
                          color=alt.Color("series:N",
                                          scale=alt.Scale(domain=list(labels),
                                                          range=[C_BAD, C_PLAN]),
                                          legend=alt.Legend(orient="top", title=None)),
                          tooltip=["series:N", alt.Tooltip("hour:Q", format=".2f"),
                                   alt.Tooltip("value:Q", format=",.3f")]))
    if bound is not None:
        layers.append(alt.Chart(pd.DataFrame({"y": [bound]}))
                      .mark_rule(color="#334155", strokeDash=[4, 3]).encode(y="y:Q"))
    if t_star is not None:
        layers.append(alt.Chart(pd.DataFrame({"x": [t_star * 0.25], "label": ["t* (first violation)"]}))
                      .mark_rule(color=C_BAD, strokeWidth=1.5).encode(x="x:Q", tooltip=["label:N"]))
    return alt.layer(*layers).properties(height=height)


def score_heatmap(scores: np.ndarray, actions: Sequence[str], mask: set[tuple[int, int]],
                  t_lo: int, t_hi: int, height: int = 230) -> alt.Chart:
    """Attribution scores |dg/du| over steps x actions; masked (repaired) entries outlined."""
    rows = []
    for t in range(t_lo, t_hi + 1):
        for a, name in enumerate(actions):
            rows.append({"step": t, "hour": f"{int(t * 0.25):02d}:{int(t % 4 * 15):02d}",
                         "action": name, "score": float(scores[t, a]),
                         "in mask": (t, a) in mask})
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        x=alt.X("hour:O", title="step (clock time)", sort=None,
                axis=alt.Axis(labelAngle=-60, labelOverlap=True)),
        y=alt.Y("action:N", sort=list(actions), title=None,
                axis=alt.Axis(labelOverlap=False)))
    heat = base.mark_rect().encode(
        color=alt.Color("score:Q", scale=alt.Scale(scheme="purples"), title="score"),
        tooltip=["step:Q", "hour:O", "action:N", alt.Tooltip("score:Q", format=".3g"),
                 "in mask:N"])
    edge = (base.transform_filter(alt.datum["in mask"])
            .mark_rect(fill=None, stroke=C_BAD, strokeWidth=1.5))
    return alt.layer(heat, edge).properties(height=height)


def bar_compare(df: pd.DataFrame, x: str, y: str, color: str | None = None,
                height: int = 220, fmt: str = ",.1f") -> alt.Chart:
    enc = {"x": alt.X(f"{x}:N", title=None, sort=None),
           "y": alt.Y(f"{y}:Q", title=y),
           "tooltip": [f"{x}:N", alt.Tooltip(f"{y}:Q", format=fmt)]}
    if color:
        enc["color"] = alt.Color(f"{color}:N", legend=None,
                                 scale=alt.Scale(range=SERIES))
    else:
        enc["color"] = alt.value(C_PLAN)
    return alt.Chart(df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3) \
        .encode(**enc).properties(height=height)
