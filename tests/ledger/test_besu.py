"""End-to-end check on the 4-validator Besu QBFT network (module M11, X5 overhead numbers).

Marked slow (excluded by default). Run with:
    uv run pytest tests/ledger/test_besu.py -m slow -s
Needs Besu (scripts/besu/download.sh) and a JDK >= 25. Generates the network if missing, starts
it (unless it is already running, in which case it is reused and left running), deploys both
contracts over HTTP JSON-RPC, commits and attests once, records the latencies to
tools/besu/network/besu_latencies.json, and stops the network it started.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "besu"
NET = Path(os.environ.get("VT_BESU_NET", ROOT / "tools" / "besu" / "network"))
BESU_BIN = (
    ROOT / "tools" / "besu" / f"besu-{os.environ.get('VT_BESU_VERSION', '26.9.0')}" / "bin" / "besu"
)
RPC_URL = (
    f"http://{os.environ.get('VT_HOST', '127.0.0.1')}:{os.environ.get('VT_RPC_BASE_PORT', '8545')}"
)

pytestmark = pytest.mark.slow


def _java25_available() -> bool:
    proc = subprocess.run(
        ["bash", "-c", f'source "{SCRIPTS / "env.sh"}" >/dev/null 2>&1'],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def _running() -> bool:
    pids = list((NET / "pids").glob("*.pid")) if (NET / "pids").exists() else []
    alive = 0
    for p in pids:
        try:
            os.kill(int(p.read_text().strip()), 0)
            alive += 1
        except (OSError, ValueError):
            pass
    return alive > 0


def _load_smoke():
    spec = importlib.util.spec_from_file_location("vt_besu_smoke", SCRIPTS / "smoke_deploy.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def besu_network():
    if not BESU_BIN.exists():
        pytest.skip("Besu not installed; run scripts/besu/download.sh")
    if not _java25_available():
        pytest.skip("Besu 26.x needs a JDK >= 25 (set VT_JAVA_HOME)")
    if not (NET / "genesis.json").exists():
        subprocess.run(
            ["uv", "run", "python", str(SCRIPTS / "generate_network.py")], cwd=ROOT, check=True
        )
    started_here = not _running()
    if started_here:
        subprocess.run(["bash", str(SCRIPTS / "start.sh")], cwd=ROOT, check=True, timeout=300)
    try:
        yield RPC_URL
    finally:
        if started_here:
            subprocess.run(["bash", str(SCRIPTS / "stop.sh")], cwd=ROOT, check=True, timeout=120)


def test_besu_deploy_commit_attest(besu_network: str, record_property) -> None:
    smoke = _load_smoke()
    summary = smoke.run_smoke(besu_network, NET / "besu_test_ledger_log.json")

    assert summary["chain_id"] == 2026
    assert summary["client"].startswith("besu/v26.9.0")
    assert summary["peers"] == 3
    assert abs(summary["block_period_s"]["mean"] - 2.0) < 0.5
    checks = summary["checks"]
    assert checks["is_executable"] and checks["verify_step"]
    assert checks["final_status"] == "CLOSED"
    assert checks["attested_root_matches"]
    assert checks["outsider_tx_rejected"], checks["outsider_rejection"]
    for ev in ("PlanCommitted", "PlanStatusChanged", "EvidenceAttested", "DeviationDetected"):
        assert ev in summary["events"]

    lat = summary["latency_s"]
    # One QBFT block (2 s) bounds inclusion; allow a missed slot plus polling overhead.
    for name in ("commit", "mark_executing", "attest", "report_deviation", "close"):
        assert 0.0 < lat[name] < 10.0, (name, lat[name])
    assert lat["gate_check_views"] < 2.0
    gas = summary["gas"]
    assert 150_000 < gas["commit"] < 300_000
    assert 50_000 < gas["attest"] < 150_000

    record = {
        "latency_s": lat,
        "gas": gas,
        "block_period_s": summary["block_period_s"],
        "deploy_total_s": summary["deploy_total_s"],
        "client": summary["client"],
    }
    (NET / "besu_latencies.json").write_text(json.dumps(record, indent=2))
    for k, v in lat.items():
        record_property(f"latency_{k}_s", round(v, 4))
    print("\nBesu QBFT latencies (s):", json.dumps(lat, indent=1))
    print("gas:", json.dumps(gas, indent=1))
