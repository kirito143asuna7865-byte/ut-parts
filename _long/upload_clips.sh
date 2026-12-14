#!/usr/bin/env bash
# Send the 15 cut clips to the release with `gh`, which measured about 1.3 MB/s
# on this line. `curl` stalled on files this large, so `gh` is the tool here.
# A clip that is already there is skipped, and a failed clip is tried again and
# again, also after a "no such host" name lookup error.
set -u
GH="/c/Users/55h2k/.ghcli/bin/gh.exe"
[ -x "$GH" ] || GH="/c/Program Files/GitHub CLI/gh.exe"
R=kirito143asuna7865-byte/ut-parts
TAG=ut-assets
cd "$(dirname "$0")/gha_stage" || exit 1

have() {
  "$GH" release view "$TAG" --repo "$R" --json assets \
    --jq '.assets[]|.name' 2>/dev/null | grep -qx "$1"
}

for I in $(seq -w 1 15); do
  F="clip-$I.mp4"
  [ -f "$F" ] || { echo "MISSING $F"; continue; }
  if have "$F"; then
    echo "SKIP $F"
    continue
  fi
  TRY=0
  while true; do
    TRY=$((TRY + 1))
    START=$(date +%s)
    echo "START $F try $TRY $(date +%H:%M:%S)"
    OUT=$("$GH" release upload "$TAG" "$F" --repo "$R" --clobber 2>&1)
    RC=$?
    TOOK=$(( $(date +%s) - START ))
    if [ "$RC" -eq 0 ] && have "$F"; then
      MB=$(( $(stat -c %s "$F") / 1048576 ))
      RATE=$(( MB / (TOOK > 0 ? TOOK : 1) ))
      echo "DONE $F ${MB}MB in ${TOOK}s (~${RATE}MB/s) $(date +%H:%M:%S)"
      break
    fi
    echo "FAIL $F try $TRY after ${TOOK}s: $(echo "$OUT" | tail -1)"
    # A long rest helps when the name lookup fails for a while.
    sleep 30
  done
done
echo "ALL FILES SENT"
