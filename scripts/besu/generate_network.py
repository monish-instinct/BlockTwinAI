"""Generate a 4-validator Besu QBFT network for VeriTwin (module M11, X5 overhead runs).

Writes, under tools/besu/network/ (override with --out):

- qbftConfigFile.json   input for `besu operator generate-blockchain-config`
- networkFiles/         Besu's output (genesis.json with the QBFT extraData, node key pairs)
- genesis.json          the network genesis (chain id 2026, QBFT, 2 s block period, London ..
                        Cancun active at genesis, development accounts funded)
- node1..node4/data/key node private keys (validators)
- node1..node4/permissions_config.toml
                        local allow-list permissioning: nodes-allowlist = the 4 validator
                        enodes, accounts-allowlist = the VeriTwin development accounts
- network.json          manifest: chain id, RPC URLs, enodes, validators, funded accounts

The development accounts are the deterministic, test-only `veritwin.ledger.chain.dev_accounts()`
(admin, committer, gate, approver0, approver1, outsider) so `Ledger.connect("http", url)` can sign
for them with no key files. Never reuse these keys anywhere real.

Usage: uv run python scripts/besu/generate_network.py [--force] [--out DIR] [--nodes 4]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from veritwin.ledger.chain import dev_accounts

ROOT = Path(__file__).resolve().parents[2]
BESU_VERSION = os.environ.get("VT_BESU_VERSION", "26.9.0")
DEFAULT_OUT = ROOT / "tools" / "besu" / "network"
CHAIN_ID = 2026
BLOCK_PERIOD_S = 2
REQUEST_TIMEOUT_S = 4
EPOCH_LENGTH = 30_000
GAS_LIMIT = 30_000_000
FUNDING_WEI = 10**24  # 1,000,000 ether per development account
QBFT_MIX_HASH = "0x63746963616c2062797a616e74696e65206661756c7420746f6c6572616e6365"


def qbft_config(n_nodes: int) -> dict:
    """Input document for `besu operator generate-blockchain-config`."""
    alloc = {
        acct.address[2:].lower(): {"balance": hex(FUNDING_WEI), "comment": f"dev:{label}"}
        for label, acct in dev_accounts().items()
    }
    return {
        "genesis": {
            "config": {
                "chainId": CHAIN_ID,
                "berlinBlock": 0,
                "londonBlock": 0,
                "shanghaiTime": 0,
                "cancunTime": 0,
                "qbft": {
                    "blockperiodseconds": BLOCK_PERIOD_S,
                    "epochlength": EPOCH_LENGTH,
                    "requesttimeoutseconds": REQUEST_TIMEOUT_S,
                },
            },
            "nonce": "0x0",
            "timestamp": "0x0",
            "gasLimit": hex(GAS_LIMIT),
            "difficulty": "0x1",
            "mixHash": QBFT_MIX_HASH,
            "coinbase": "0x0000000000000000000000000000000000000000",
            "alloc": alloc,
        },
        "blockchain": {"nodes": {"generate": True, "count": n_nodes}},
    }


def java_env() -> dict[str, str]:
    """Environment with JAVA_HOME set by scripts/besu/env.sh (JDK >= 25)."""
    env_sh = Path(__file__).with_name("env.sh")
    out = subprocess.run(
        ["bash", "-c", f'source "{env_sh}" >/dev/null && printf %s "$JAVA_HOME"'],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0 or not out.stdout:
        sys.exit(f"could not find a JDK >= 25 for Besu: {out.stderr.strip()}")
    env = {k: v for k, v in os.environ.items() if not k.startswith("BESU_")}
    env["JAVA_HOME"] = out.stdout
    return env


def generate(out: Path, n_nodes: int, rpc_base: int, p2p_base: int, host: str) -> dict:
    besu = ROOT / "tools" / "besu" / f"besu-{BESU_VERSION}" / "bin" / "besu"
    if not besu.exists():
        sys.exit(f"{besu} not found; run scripts/besu/download.sh first")
    out.mkdir(parents=True)
    cfg_path = out / "qbftConfigFile.json"
    cfg_path.write_text(json.dumps(qbft_config(n_nodes), indent=2))
    files = out / "networkFiles"
    subprocess.run(
        [
            str(besu),
            "operator",
            "generate-blockchain-config",
            f"--config-file={cfg_path}",
            f"--to={files}",
            "--private-key-file-name=key",
            "--public-key-file-name=key.pub",
        ],
        env=java_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    shutil.copy(files / "genesis.json", out / "genesis.json")
    key_dirs = sorted(p for p in (files / "keys").iterdir() if p.is_dir())
    if len(key_dirs) != n_nodes:
        sys.exit(f"expected {n_nodes} key pairs, found {len(key_dirs)}")

    nodes = []
    for i, kd in enumerate(key_dirs, start=1):
        pub = (kd / "key.pub").read_text().strip().removeprefix("0x")
        p2p = p2p_base + i - 1
        nodes.append(
            {
                "name": f"node{i}",
                "validator_address": kd.name,
                "enode": f"enode://{pub}@{host}:{p2p}",
                "p2p_port": p2p,
                "rpc_port": rpc_base + i - 1,
                "rpc_url": f"http://{host}:{rpc_base + i - 1}",
                "data_path": str(out / f"node{i}" / "data"),
            }
        )
        data = out / f"node{i}" / "data"
        data.mkdir(parents=True)
        shutil.copy(kd / "key", data / "key")
        os.chmod(data / "key", 0o600)

    accounts = {label: a.address for label, a in dev_accounts().items()}
    enodes = [n["enode"] for n in nodes]
    toml = (
        "# Local allow-list permissioning (Besu --permissions-*-config-file).\n"
        "accounts-allowlist=[" + ",".join(f'"{a}"' for a in accounts.values()) + "]\n"
        "nodes-allowlist=[" + ",".join(f'"{e}"' for e in enodes) + "]\n"
    )
    for i in range(1, n_nodes + 1):
        (out / f"node{i}" / "permissions_config.toml").write_text(toml)

    manifest = {
        "besu_version": BESU_VERSION,
        "chain_id": CHAIN_ID,
        "consensus": "qbft",
        "block_period_s": BLOCK_PERIOD_S,
        "request_timeout_s": REQUEST_TIMEOUT_S,
        "gas_limit": GAS_LIMIT,
        "evm_milestones": ["berlin", "london", "shanghai", "cancun"],
        "permissioning": "local allow-list (nodes + accounts)",
        "nodes": nodes,
        "bootnode": enodes[0],
        "accounts": accounts,
        "note": "development network; account keys are public test-only keys",
    }
    (out / "network.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the VeriTwin Besu QBFT network")
    env = os.environ.get
    ap.add_argument("--out", type=Path, default=Path(env("VT_BESU_NET", str(DEFAULT_OUT))))
    ap.add_argument("--nodes", type=int, default=int(env("VT_BESU_NODES", "4")))
    ap.add_argument("--rpc-base-port", type=int, default=int(env("VT_RPC_BASE_PORT", "8545")))
    ap.add_argument("--p2p-base-port", type=int, default=int(env("VT_P2P_BASE_PORT", "30303")))
    ap.add_argument("--host", default=os.environ.get("VT_HOST", "127.0.0.1"))
    ap.add_argument("--force", action="store_true", help="delete an existing network first")
    args = ap.parse_args()
    if args.nodes < 4:
        sys.exit("QBFT needs at least 4 validators to tolerate one fault")
    if args.out.exists():
        if not args.force:
            print(f"{args.out} exists; use --force to regenerate")
            return
        if (args.out / "pids").exists() and any((args.out / "pids").iterdir()):
            sys.exit("network looks running (pid files present); run scripts/besu/stop.sh first")
        shutil.rmtree(args.out)
    manifest = generate(args.out, args.nodes, args.rpc_base_port, args.p2p_base_port, args.host)
    print(json.dumps({k: manifest[k] for k in ("chain_id", "bootnode", "accounts")}, indent=2))
    for n in manifest["nodes"]:
        print(n["name"], n["validator_address"], n["rpc_url"])


if __name__ == "__main__":
    main()
