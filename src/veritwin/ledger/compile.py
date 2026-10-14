"""Compile the VeriTwin Solidity contracts (module M11) with py-solc-x and cache the build.

`compile_contracts()` returns ABI and bytecode for `DecisionRegistry` and `EvidenceRegistry`.
Sources are `contracts/*.sol`; OpenZeppelin Contracts 5.6.1 is resolved from
`contracts/node_modules/@openzeppelin/contracts` (pinned in `contracts/package.json`, installed
with `npm install`). The compiler is solc 0.8.28; py-solc-x downloads it from
binaries.soliditylang.org on first use (into `~/.solcx`).

Build artifacts go to `contracts/build/<Name>.json` plus `contracts/build/manifest.json`, which
records a SHA-256 fingerprint of the sources, the OpenZeppelin version, the compiler version and
the settings. When the fingerprint matches, the cached artifacts are returned without invoking
(or even installing) solc, so tests run offline once the build has been made.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from veritwin.spec import REPO_ROOT

SOLC_VERSION = "0.8.28"
OPENZEPPELIN_VERSION = "5.6.1"
# OpenZeppelin 5.6 uses MCOPY (EIP-5656), so the target is Cancun; py-evm runs it and the Besu
# QBFT genesis in scripts/besu enables Cancun at time 0.
EVM_VERSION = "cancun"
OPTIMIZER_RUNS = 200

CONTRACTS_DIR = REPO_ROOT / "contracts"
BUILD_DIR = CONTRACTS_DIR / "build"
OZ_DIR = CONTRACTS_DIR / "node_modules" / "@openzeppelin" / "contracts"
CONTRACT_NAMES: tuple[str, ...] = ("DecisionRegistry", "EvidenceRegistry")
MANIFEST_NAME = "manifest.json"


class CompileError(RuntimeError):
    """Raised when the contracts cannot be compiled (missing dependency or solc error)."""


@dataclass(frozen=True)
class CompiledContract:
    """One compiled contract: ABI, creation bytecode and runtime bytecode (0x-prefixed hex)."""

    name: str
    abi: list[dict[str, Any]]
    bytecode: str
    deployed_bytecode: str
    source: str

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "abi": self.abi,
            "bytecode": self.bytecode,
            "deployed_bytecode": self.deployed_bytecode,
            "source": self.source,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> CompiledContract:
        return cls(
            name=d["name"],
            abi=d["abi"],
            bytecode=d["bytecode"],
            deployed_bytecode=d["deployed_bytecode"],
            source=d["source"],
        )


def _settings() -> dict[str, Any]:
    return {
        "optimizer": {"enabled": True, "runs": OPTIMIZER_RUNS},
        "evmVersion": EVM_VERSION,
        "remappings": ["@openzeppelin/contracts/=node_modules/@openzeppelin/contracts/"],
        "outputSelection": {
            "*": {"*": ["abi", "evm.bytecode.object", "evm.deployedBytecode.object"]}
        },
    }


def _source_files(contracts_dir: Path) -> list[Path]:
    return sorted(contracts_dir.glob("*.sol"))


def source_fingerprint(contracts_dir: Path = CONTRACTS_DIR) -> str:
    """SHA-256 over the contract sources, OpenZeppelin version, solc version and settings."""
    h = hashlib.sha256()
    for path in _source_files(contracts_dir):
        h.update(path.name.encode())
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    h.update(f"oz={OPENZEPPELIN_VERSION};solc={SOLC_VERSION};".encode())
    h.update(json.dumps(_settings(), sort_keys=True).encode())
    return h.hexdigest()


def _installed_oz_version(contracts_dir: Path) -> str | None:
    pkg = contracts_dir / "node_modules" / "@openzeppelin" / "contracts" / "package.json"
    if not pkg.exists():
        return None
    return str(json.loads(pkg.read_text())["version"])


def ensure_openzeppelin(contracts_dir: Path = CONTRACTS_DIR) -> None:
    """Make sure OpenZeppelin Contracts OPENZEPPELIN_VERSION is in contracts/node_modules.

    Runs `npm install` (needs npm and network) when it is missing or the wrong version.
    """
    if _installed_oz_version(contracts_dir) == OPENZEPPELIN_VERSION:
        return
    npm = shutil.which("npm")
    if npm is None:
        raise CompileError(
            "OpenZeppelin Contracts not installed and npm not found; run `npm install` in "
            f"{contracts_dir}"
        )
    proc = subprocess.run(
        [npm, "install", "--no-audit", "--no-fund"],
        cwd=contracts_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    found = _installed_oz_version(contracts_dir)
    if proc.returncode != 0 or found != OPENZEPPELIN_VERSION:
        raise CompileError(
            f"npm install failed or installed OpenZeppelin {found!r} instead of "
            f"{OPENZEPPELIN_VERSION}: {proc.stderr[-2000:]}"
        )


def ensure_solc(version: str = SOLC_VERSION) -> Path:
    """Return the path of solc `version`, downloading it with py-solc-x on first use."""
    import solcx

    installed = {str(v) for v in solcx.get_installed_solc_versions()}
    if version not in installed:
        try:
            solcx.install_solc(version)
        except Exception as exc:  # network or platform failure
            raise CompileError(f"could not install solc {version}: {exc}") from exc
    from solcx.install import get_executable

    return Path(get_executable(version))


def _load_cache(build_dir: Path, fingerprint: str) -> dict[str, CompiledContract] | None:
    manifest_path = build_dir / MANIFEST_NAME
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("fingerprint") != fingerprint:
            return None
        out: dict[str, CompiledContract] = {}
        for name in CONTRACT_NAMES:
            out[name] = CompiledContract.from_json(
                json.loads((build_dir / f"{name}.json").read_text())
            )
        return out
    except (OSError, ValueError, KeyError):
        return None


def _write_cache(build_dir: Path, fingerprint: str, contracts: dict[str, CompiledContract]) -> None:
    build_dir.mkdir(parents=True, exist_ok=True)
    for name, c in contracts.items():
        (build_dir / f"{name}.json").write_text(json.dumps(c.to_json(), indent=1))
    manifest = {
        "fingerprint": fingerprint,
        "solc_version": SOLC_VERSION,
        "openzeppelin_version": OPENZEPPELIN_VERSION,
        "settings": _settings(),
        "contracts": {
            name: {
                "bytecode_sha256": hashlib.sha256(bytes.fromhex(c.bytecode[2:])).hexdigest(),
                "bytecode_bytes": (len(c.bytecode) - 2) // 2,
                "deployed_bytes": (len(c.deployed_bytecode) - 2) // 2,
            }
            for name, c in contracts.items()
        },
    }
    (build_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1, sort_keys=True))


def _run_solc(contracts_dir: Path) -> dict[str, CompiledContract]:
    import solcx

    ensure_openzeppelin(contracts_dir)
    solc = ensure_solc()
    sources = {p.name: {"content": p.read_text()} for p in _source_files(contracts_dir)}
    if not sources:
        raise CompileError(f"no .sol files in {contracts_dir}")
    std_input = {"language": "Solidity", "sources": sources, "settings": _settings()}
    try:
        out = solcx.compile_standard(
            std_input,
            base_path=str(contracts_dir),
            allow_paths=[str(contracts_dir)],
            solc_binary=solc,
        )
    except solcx.exceptions.SolcError as exc:
        raise CompileError(str(exc)[:4000]) from exc
    errors = [e for e in out.get("errors", []) if e.get("severity") == "error"]
    if errors:
        raise CompileError("\n".join(e.get("formattedMessage", str(e)) for e in errors))

    result: dict[str, CompiledContract] = {}
    for src_name, by_name in out["contracts"].items():
        for name, art in by_name.items():
            if name not in CONTRACT_NAMES:
                continue
            result[name] = CompiledContract(
                name=name,
                abi=art["abi"],
                bytecode="0x" + art["evm"]["bytecode"]["object"],
                deployed_bytecode="0x" + art["evm"]["deployedBytecode"]["object"],
                source=src_name,
            )
    missing = set(CONTRACT_NAMES) - set(result)
    if missing:
        raise CompileError(f"compiler output lacks contracts {sorted(missing)}")
    return result


def compile_contracts(
    *,
    force: bool = False,
    contracts_dir: Path = CONTRACTS_DIR,
    build_dir: Path | None = None,
) -> dict[str, CompiledContract]:
    """Compile (or load from cache) DecisionRegistry and EvidenceRegistry.

    Args:
        force: recompile even if the cache fingerprint matches.
        contracts_dir: directory holding the `.sol` sources and `node_modules`.
        build_dir: cache directory (default `<contracts_dir>/build`).

    Returns:
        Mapping contract name -> CompiledContract.
    """
    build = build_dir if build_dir is not None else contracts_dir / "build"
    fingerprint = source_fingerprint(contracts_dir)
    if not force:
        cached = _load_cache(build, fingerprint)
        if cached is not None:
            return cached
    contracts = _run_solc(contracts_dir)
    _write_cache(build, fingerprint, contracts)
    return contracts


def main() -> None:
    """CLI: `uv run python -m veritwin.ledger.compile [--force]` (prints the manifest)."""
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="ignore the build cache")
    args = ap.parse_args()
    compile_contracts(force=args.force)
    print((BUILD_DIR / MANIFEST_NAME).read_text())


if __name__ == "__main__":
    main()
