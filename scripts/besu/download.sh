#!/usr/bin/env bash
# Download Hyperledger Besu from the official besu-eth/besu GitHub release into tools/besu/,
# verify its SHA-256 against the value published in the release notes, and unpack it.
# Idempotent: does nothing when tools/besu/besu-$VT_BESU_VERSION/bin/besu already exists.
# Needs: curl, tar, shasum (macOS) or sha256sum, Java 21 to run Besu.
set -euo pipefail

VT_BESU_VERSION="${VT_BESU_VERSION:-26.9.0}"
# sha256 of besu-26.9.0.tar.gz from https://github.com/besu-eth/besu/releases/tag/26.9.0
BESU_SHA256_26_9_0="172b29069837f13436a20bd7c8234aeca67917d8a378e81e2bd4a205c57540ea"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TOOLS="$ROOT/tools/besu"
DL="$TOOLS/downloads"
ARCHIVE="besu-$VT_BESU_VERSION.tar.gz"
URL="https://github.com/besu-eth/besu/releases/download/$VT_BESU_VERSION/$ARCHIVE"
DEST="$TOOLS/besu-$VT_BESU_VERSION"

if [[ -x "$DEST/bin/besu" ]]; then
  echo "Besu $VT_BESU_VERSION already installed at $DEST"
  exit 0
fi

if [[ "$VT_BESU_VERSION" == "26.9.0" ]]; then
  EXPECTED="$BESU_SHA256_26_9_0"
else
  EXPECTED="${VT_BESU_SHA256:?set VT_BESU_SHA256 for Besu versions other than 26.9.0}"
fi

mkdir -p "$DL"
if [[ ! -f "$DL/$ARCHIVE" ]]; then
  echo "Downloading $URL"
  curl -fL --retry 3 -o "$DL/$ARCHIVE.part" "$URL"
  mv "$DL/$ARCHIVE.part" "$DL/$ARCHIVE"
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum "$DL/$ARCHIVE" | awk '{print $1}')"
else
  ACTUAL="$(shasum -a 256 "$DL/$ARCHIVE" | awk '{print $1}')"
fi
if [[ "$ACTUAL" != "$EXPECTED" ]]; then
  echo "SHA-256 mismatch for $ARCHIVE: expected $EXPECTED, got $ACTUAL" >&2
  rm -f "$DL/$ARCHIVE"
  exit 1
fi
echo "SHA-256 verified: $ACTUAL"

# Unpack into a fresh staging directory, then move into place.
STAGE="$(mktemp -d "$TOOLS/.unpack.XXXXXX")"
tar -xzf "$DL/$ARCHIVE" -C "$STAGE"
if [[ ! -x "$STAGE/besu-$VT_BESU_VERSION/bin/besu" ]]; then
  echo "unexpected archive layout in $ARCHIVE" >&2
  rm -rf "$STAGE"
  exit 1
fi
mv "$STAGE/besu-$VT_BESU_VERSION" "$DEST"
rm -rf "$STAGE"
# shellcheck source=env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
"$DEST/bin/besu" --version
