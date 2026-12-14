#!/usr/bin/env bash
# Send the 11 CEO clips + ends.zip to release ut-assets-ceo11. Skip existing.
set -u
GH="/c/Users/55h2k/.ghcli/bin/gh.exe"
[ -x "$GH" ] || GH="/c/Program Files/GitHub CLI/gh.exe"
R=kirito143asuna7865-byte/ut-parts
TAG=ut-assets-ceo11

have() {
  "$GH" release view "$TAG" --repo "$R" --json assets \
    --jq '.assets[]|.name' 2>/dev/null | grep -qx "$1"
}

# make the release + ends.zip
"$GH" release view "$TAG" --repo "$R" >/dev/null 2>&1 || \
  "$GH" release create "$TAG" --repo "$R" --title "CEO 11 parts" \
    --notes "CEO video clips (ceo-clip-01..11) and finished parts Part 01..11."

cd "$(dirname "$0")" || exit 1
if have "ends.zip"; then
  echo "SKIP ends.zip"
else
  while true; do
    echo "START ends.zip $(date +%H:%M:%S)"
    if "$GH" release upload "$TAG" "gha_stage/ends.zip" --repo "$R" --clobber && have "ends.zip"; then
      echo "DONE ends.zip"; break
    fi
    echo "FAIL ends.zip, retry in 30s"; sleep 30
  done
fi

cd "$(dirname "$0")/cut_ceo11" || exit 1
for I in $(seq -w 1 11); do
  F="ceo-clip-$I.mp4"
  [ -f "clip-$I.mp4" ] || { echo "MISSING clip-$I.mp4"; continue; }
  if have "$F"; then echo "SKIP $F"; continue; fi
  TRY=0
  while true; do
    TRY=$((TRY + 1)); START=$(date +%s)
    echo "START $F try $TRY $(date +%H:%M:%S)"
    OUT=$("$GH" release upload "$TAG" "clip-$I.mp4#${F}" --repo "$R" --clobber 2>&1)
    RC=$?; TOOK=$(( $(date +%s) - START ))
    if [ "$RC" -eq 0 ] && have "$F"; then
      echo "DONE $F in ${TOOK}s $(date +%H:%M:%S)"; break
    fi
    echo "FAIL $F try $TRY after ${TOOK}s: $(echo "$OUT" | tail -1)"
    sleep 30
  done
done
echo "ALL CEO CLIPS SENT"
