#!/usr/bin/env bash
# Builds a whole country's 3D map tiles on a rented server and puts them in the R2 bucket. Country so far: nl.
#   run_country.sh nl          dry run: installs what is needed, checks keys and disk, builds and uploads NOTHING
#   run_country.sh nl trial    the real thing for central Amsterdam only (49 map tiles)
#   run_country.sh nl go       the whole country, in the background; safe to run again after a stop, it carries on
#   run_country.sh nl status   how far it is        run_country.sh nl stop   stop it
# Settings (environment): WORK (work folder), ENV_FILE (file with the four R2 values), TO (r2, or folder:/path for a test),
# WORKERS, BOX (W,S,E,N in degrees: only this area).
set -euo pipefail
C="${1:-}"; DO="${2:-dry}"; HERE="$(cd "$(dirname "$0")" && pwd)"
[ "$C" = nl ] || { sed -n '2,8p' "$0"; exit 2; }
WORK="${WORK:-$HOME/city3d-$C}"; ENV_FILE="${ENV_FILE:-$HOME/r2.env}"; TO="${TO:-r2}"; BOX="${BOX:-}"; LOG="$WORK/log.txt"; PID="$WORK/pid"
mkdir -p "$WORK"
running() { [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; }

case "$DO" in
  status) running && echo "running" || echo "not running"; tail -n 6 "$LOG" 2>/dev/null || echo "no log yet"; df -h "$WORK" | tail -1; exit 0;;
  stop)
    if running; then
      G="$(cat "$PID")"; kill -- "-$G" 2>/dev/null || true
      for _ in $(seq 20); do kill -0 -- "-$G" 2>/dev/null || break; sleep 1; done; kill -9 -- "-$G" 2>/dev/null || true
      echo "stopped; 'go' carries on where it was"
    else echo "it was not running"; fi; rm -f "$PID"; exit 0;;
  dry|trial|go|_work) ;;
  *) sed -n '2,8p' "$0"; exit 2;;
esac

if [ "$TO" = r2 ]; then
  if [ -f "$ENV_FILE" ]; then
    chmod 600 "$ENV_FILE"; set -a; . "$ENV_FILE"; set +a        # never printed
  else echo "the file $ENV_FILE with the four R2 values is not there yet"; [ "$DO" = dry ] || exit 1; fi
fi

PY="${PY:-$WORK/venv/bin/python}"
if [ ! -x "$PY" ]; then
  echo "installing (a minute or two) ..."
  if ! python3 -c 'import ensurepip' 2>/dev/null; then apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -yq python3-venv; fi
  python3 -m venv "$WORK/venv" && "$PY" -m pip install -q -r "$HERE/requirements.txt" || { rm -rf "$WORK/venv"; exit 1; }
fi
ulimit -n 65536 2>/dev/null || true
export GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR
build() { "$PY" -u "$HERE/nl_build.py" "$1" --work "$WORK" --to "$TO" --workers "${WORKERS:-0}" ${2:+--box "$2"} "${@:3}"; }

case "$DO" in
  dry) build plan "$BOX"; echo "Nothing was uploaded. Next: $0 $C trial, then: $0 $C go";;
  trial) running && { echo "a run is going on; stop it first"; exit 1; }; build run "${BOX:-4.86145,52.35212,4.92737,52.39236}"; echo "trial done";;
  go)
    running && { echo "already running; see: $0 $C status"; exit 0; }
    WORK="$WORK" ENV_FILE="$ENV_FILE" TO="$TO" BOX="$BOX" WORKERS="${WORKERS:-0}" setsid nohup "$0" "$C" _work >>"$LOG" 2>&1 </dev/null &
    echo $! >"$PID"; echo "started; you may close this window. Look with: $0 $C status";;
  _work)
    # a source that is down for a while should not end the run: up to 8 rounds, each doing only what is still missing
    for round in 1 2 3 4 5 6 7 8; do
      f=0; [ "$round" -ge 7 ] && f=25       # at the end a few bad tiles out of 50,000 may be left out; they are listed in failed_*.json
      if build run "$BOX" --forgive "$f"; then echo "ALL DONE $(date -u). Now delete the server, or it keeps costing money."; exit 0; fi
      echo "round $round ended early; trying again in $((round * 60)) s"; sleep $((round * 60))
    done
    echo "GAVE UP after 8 rounds: see $WORK/failed_*.json"; exit 1;;
esac
