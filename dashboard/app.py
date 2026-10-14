"""VeriTwin dashboard (M16).

Launch:  uv run streamlit run dashboard/app.py

Pages: Overview (run KPIs and plant time series), Plan (committed plan, constraint margins,
plan vs actual), Repair (violating plan, attributed steps, repaired plan), Ledger audit
(offline re-verification of roots, proofs, artifacts and evidence, tamper demo through the
real execution gate), Approvals (pending plans, dev-key signing) and Experiments
(``results/xN``). Every page reads files only and degrades gracefully when a file is missing.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st

from dashboard import data as D
from dashboard import views_audit, views_ops

PAGES = {
    "Overview": views_ops.page_overview,
    "Plan": views_ops.page_plan,
    "Repair": views_ops.page_repair,
    "Ledger audit": views_audit.page_ledger,
    "Approvals": views_audit.page_approvals,
    "Experiments": views_audit.page_experiments,
}
NEEDS_RUN = {"Overview", "Plan", "Repair", "Ledger audit", "Approvals"}

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1400px;}
div[data-testid="stMetric"] {background: rgba(37,99,235,0.06); border: 1px solid
  rgba(37,99,235,0.18); border-radius: 10px; padding: 10px 14px;}
div[data-testid="stMetricLabel"] p {font-size: 0.82rem; opacity: 0.8;}
.vt-badge {display:inline-block; padding:2px 10px; border-radius:999px; font-weight:600;
  font-size:0.8rem; margin-right:6px;}
.vt-pass {background:#dcfce7; color:#166534;}
.vt-fail {background:#fee2e2; color:#991b1b;}
.vt-info {background:#e0e7ff; color:#3730a3;}
.vt-hash {font-family: ui-monospace, Menlo, monospace; font-size: 0.78rem; word-break: break-all;}
.vt-sub {opacity:0.75; font-size:0.9rem; margin-top:-0.6rem;}
</style>
"""


@st.cache_data(show_spinner=False)
def _load_run_cached(path: str, signature: tuple) -> D.RunData:
    return D.load_run(path)


def run_signature(path: Path) -> tuple:
    """Cheap change detector: (number of files, newest mtime) of the run directory."""
    n, newest = 0, 0.0
    try:
        for p in path.rglob("*"):
            n += 1
            newest = max(newest, p.stat().st_mtime)
    except OSError:
        pass
    return n, newest


def load_run(path: Path) -> D.RunData:
    return _load_run_cached(str(path), run_signature(path))


def _pick_default_run(runs: dict[str, Path]) -> int:
    """Prefer a complete ledger run (plans + chain log + daily summary), newest first; runs
    still being written (plans only) rank below the demo run."""
    def score(p: Path) -> int:
        has_plans = (p / "plans").is_dir()
        has_log = any(p.glob("ledger*.json"))
        has_summary = (p / "daily_summary.json").is_file() or (p / "daily_summary.csv").is_file()
        return 4 * (has_plans and has_log and has_summary) + 2 * has_log + has_summary

    labels = list(runs)
    best = max(range(len(labels)), key=lambda i: (score(runs[labels[i]]), -i))
    return best


def sidebar() -> tuple[str, D.RunData | None, dict[str, Path]]:
    st.sidebar.markdown("## VeriTwin")
    st.sidebar.caption("Verifiable generative digital twin: plan, repair, commit, audit.")
    page = st.sidebar.radio("Page", list(PAGES), key="page")
    runs = D.discover_runs()
    rd = None
    if runs:
        labels = list(runs)
        default = _pick_default_run(runs)
        label = st.sidebar.selectbox("Run", labels, index=default, key="run",
                                     help="Folders under runs/ (closed-loop runs, simulations) "
                                          "and the dashboard's live-built demo run.")
        rd = load_run(runs[label])
        found = {
            "daily summary": rd.days is not None,
            "telemetry": rd.telemetry is not None,
            "plan packages": bool(rd.packages),
            "ledger log": rd.ledger_log is not None,
            "evidence": rd.evidence is not None,
            "repair record": rd.repair is not None,
        }
        have = [k for k, v in found.items() if v]
        st.sidebar.caption("Found in this run: " + (", ".join(have) or "nothing recognised"))
    else:
        st.sidebar.info("No runs found under runs/.")
    with st.sidebar.expander("Demo run (computed live)", expanded=not any(
            (p / "plans").is_dir() for p in runs.values())):
        st.caption("Builds a full pipeline run with the real components: twin rollout, "
                   "attribution + bounded repair of a violating plan, EIP-712 approval, "
                   "commit on an in-process chain, execution gate, 24 h on the plant "
                   "emulator with hourly evidence attestation. Takes 1-3 minutes.")
        if st.button("Build / rebuild demo run", key="build_demo"):
            from dashboard.demo import build_demo_run

            with st.spinner("Running twin, repair, chain, gate and plant ..."):
                try:
                    import shutil

                    tmp = D.DEMO_DIR.with_name(D.DEMO_DIR.name + "_new")
                    shutil.rmtree(tmp, ignore_errors=True)
                    build_demo_run(tmp)  # the old demo run stays usable if this fails
                    shutil.rmtree(D.DEMO_DIR, ignore_errors=True)
                    tmp.rename(D.DEMO_DIR)
                    st.cache_data.clear()
                    st.success("Demo run built. Select 'dashboard demo (live-built)'.")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Demo build failed: {type(exc).__name__}: {exc}")
    return page, rd, runs


def main() -> None:
    st.set_page_config(page_title="VeriTwin dashboard", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    page, rd, runs = sidebar()
    if page in NEEDS_RUN and rd is None:
        st.title(page)
        st.info("No run outputs found. Run `uv run python scripts/simulate_day.py` or "
                "`scripts/run_closed_loop.py`, or build the demo run from the sidebar.")
        return
    try:
        if page in NEEDS_RUN:
            PAGES[page](rd, runs)
        else:
            PAGES[page]()
    except Exception as exc:  # noqa: BLE001 - a page must never take the app down
        st.error(f"This page hit an unexpected problem: {type(exc).__name__}: {exc}")
        with st.expander("Details"):
            st.exception(exc)


main()
