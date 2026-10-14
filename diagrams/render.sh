#!/bin/zsh
# Renders each figure in src/ to PNG (2x) and vector PDF using headless Chrome.
# Usage: ./render.sh fig1-ipo [fig2-flow ...]
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DIR=${0:A:h}
PROFILE=$(mktemp -d ${TMPDIR:-/tmp}/veritwin-chrome.XXXXXX); trap "rm -rf $PROFILE" EXIT
FLAGS=(--headless=new --disable-gpu --no-first-run --no-default-browser-check --hide-scrollbars --user-data-dir="$PROFILE")
mkdir -p "$DIR/png" "$DIR/pdf"
# run Chrome with a 30 s guard so a stuck render never hangs the script
chrome() { "$CHROME" "${FLAGS[@]}" "$@" 2>/dev/null & local pid=$!; for i in {1..12}; do sleep 1; kill -0 $pid 2>/dev/null || return 0; done; kill $pid 2>/dev/null; :; }
for name in "$@"; do
  url="file://$DIR/src/$name.html"
  H=$(chrome --dump-dom "$url" | grep -o 'data-height="[0-9]*"' | grep -o '[0-9]*')
  [[ -z "$H" ]] && { echo "$name: no height (JS error?)"; continue; }
  chrome --force-device-scale-factor=2 --window-size=880,$H --screenshot="$DIR/png/$name.png" "$url" >/dev/null
  chrome --no-pdf-header-footer --print-to-pdf="$DIR/pdf/$name.pdf" "$url" >/dev/null
  echo "$name: 880x$H -> png/$name.png, pdf/$name.pdf"
done
