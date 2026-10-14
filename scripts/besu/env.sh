#!/usr/bin/env bash
# Shared settings for the VeriTwin Besu QBFT scripts. Source it: `source scripts/besu/env.sh`.
# Override any VT_* variable from the environment before sourcing.
# Note: Besu treats every BESU_<OPTION> environment variable as a CLI option, so the
# variables here use the VT_ prefix and are not named BESU_*.

# BASH_SOURCE under bash; $0 is the sourced file under zsh.
VT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"
VT_BESU_VERSION="${VT_BESU_VERSION:-26.9.0}"
VT_BESU_TOOLS="$VT_ROOT/tools/besu"
VT_BESU_HOME="${VT_BESU_HOME:-$VT_BESU_TOOLS/besu-$VT_BESU_VERSION}"
VT_BESU_BIN="$VT_BESU_HOME/bin/besu"
VT_BESU_NET="${VT_BESU_NET:-$VT_BESU_TOOLS/network}"
VT_BESU_NODES="${VT_BESU_NODES:-4}"
VT_RPC_BASE_PORT="${VT_RPC_BASE_PORT:-8545}"
VT_P2P_BASE_PORT="${VT_P2P_BASE_PORT:-30303}"
VT_HOST="${VT_HOST:-127.0.0.1}"

# Besu 26.x needs Java 25 or newer. Prefer VT_JAVA_HOME, then JAVA_HOME, then common install
# locations (Homebrew keg-only OpenJDK, /usr/libexec/java_home).
_vt_java_major() {
  "$1/bin/java" -version 2>&1 | awk -F '"' '/version/ {print $2}' | sed 's/^1\.//' | cut -d'.' -f1
}
_vt_pick_java() {
  local c v
  for c in "${VT_JAVA_HOME:-}" "${JAVA_HOME:-}" /opt/homebrew/opt/openjdk@25 \
           /opt/homebrew/opt/openjdk /usr/local/opt/openjdk@25 /usr/local/opt/openjdk \
           "$(/usr/libexec/java_home -v 25+ 2>/dev/null || true)"; do
    if [[ -n "$c" && -x "$c/bin/java" ]]; then
      v="$(_vt_java_major "$c")"
      if [[ "$v" =~ ^[0-9]+$ && "$v" -ge 25 ]]; then
        echo "$c"
        return 0
      fi
    fi
  done
  return 1
}
if ! VT_JAVA_HOME="$(_vt_pick_java)"; then
  echo "Besu $VT_BESU_VERSION needs Java >= 25; set VT_JAVA_HOME to a JDK 25 install" >&2
  return 1 2>/dev/null || exit 1
fi
export JAVA_HOME="$VT_JAVA_HOME"
