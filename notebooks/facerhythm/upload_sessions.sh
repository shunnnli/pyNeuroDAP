#!/bin/bash
# Upload prepared sessions to Kempner, or download their results.
#
#   ./upload_sessions.sh                 upload every session in prepared_sessions.txt
#   ./upload_sessions.sh SESSION ...     upload these session folders
#   ./upload_sessions.sh --download      download facerhythm_results.npz for the sessions
#   ./upload_sessions.sh --match M431    only sessions whose name contains M431
#                                        (works with or without --download; repeat
#                                        --match to select several animals)
#   ./upload_sessions.sh --match M431 --jobs 4
#                                        transfer 4 sessions at a time (default 1)
#
# Also runs on the HMS O2 transfer node (much faster than from the Mac): copy
# this folder's scripts and prepared_sessions.txt there and run the same
# commands; /Volumes/Neurobio paths are read from /n/files/Neurobio.
#
# Each session ends up as <REMOTE_DIR>/data/<session>/ holding the video and
# facerhythm/{ROIs.h5,params.json}. The run scripts go to <REMOTE_DIR>/.
# You log in once (password + 2FA); every transfer reuses that connection.

set -euo pipefail

REMOTE_USER="${REMOTE_USER:-shunnnli}"
REMOTE_HOST="${REMOTE_HOST:-login.rc.fas.harvard.edu}"
REMOTE_DIR="${REMOTE_DIR:-/n/holylfs06/LABS/bsabatini_lab/Lab/shunnnli/facerhythm}"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
remote="$REMOTE_USER@$REMOTE_HOST"

mode=upload
jobs=1
matches=()
args=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --download) mode=download ;;
    --match) [ "$#" -ge 2 ] || { echo "--match needs a value"; exit 1; }; matches+=("$2"); shift ;;
    --jobs) [ "$#" -ge 2 ] || { echo "--jobs needs a number"; exit 1; }; jobs="$2"; shift ;;
    --*) echo "Unknown option: $1"; exit 1 ;;
    *) args+=("$1") ;;
  esac
  shift
done

sessions=()
if [ "${#args[@]}" -gt 0 ]; then
  sessions=("${args[@]}")
else
  list="$here/prepared_sessions.txt"
  [ -f "$list" ] || { echo "No sessions given and $list not found. Run prepare_sessions.py first."; exit 1; }
  while IFS= read -r line; do [ -n "$line" ] && sessions+=("$line"); done < "$list"
fi
# On the HMS O2 transfer node the Neurobio share is at /n/files/Neurobio rather
# than /Volumes/Neurobio. Session paths from the list are rewritten to match.
# Override with NEUROBIO_ROOT=/some/path if it is mounted elsewhere.
mac_root="/Volumes/Neurobio"
if [ -z "${NEUROBIO_ROOT:-}" ] && [ ! -d "$mac_root" ] && [ -d /n/files/Neurobio ]; then
  NEUROBIO_ROOT=/n/files/Neurobio
fi
if [ -n "${NEUROBIO_ROOT:-}" ] && [ "$NEUROBIO_ROOT" != "$mac_root" ]; then
  for i in "${!sessions[@]}"; do
    case "${sessions[$i]}" in "$mac_root"/*) sessions[$i]="$NEUROBIO_ROOT${sessions[$i]#"$mac_root"}" ;; esac
  done
  echo "Reading sessions from $NEUROBIO_ROOT"
fi
if [ "${#matches[@]}" -gt 0 ]; then
  kept=()
  for folder in "${sessions[@]}"; do
    name="$(basename "${folder%/}")"
    for m in "${matches[@]}"; do
      if [[ "$name" == *"$m"* ]]; then kept+=("$folder"); break; fi
    done
  done
  [ "${#kept[@]}" -gt 0 ] || { echo "No session name contains: ${matches[*]}"; exit 1; }
  sessions=("${kept[@]}")
fi
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] && [ "$jobs" -le 8 ] || { echo "--jobs must be a number from 1 to 8"; exit 1; }
echo "${#sessions[@]} sessions, mode: $mode, remote: $remote:$REMOTE_DIR"

# One shared connection, closed when the script exits
socket="$HOME/.ssh/facerhythm-%r@%h-%p"
ssh_opts=(-o ControlMaster=auto -o ControlPath="$socket" -o ControlPersist=4h)
echo "Connecting to $remote (expect a password and verification code prompt)..."
if ! ssh -o ConnectTimeout=20 "${ssh_opts[@]}" "$remote" true; then
  echo "Could not log in to $remote. Test with:  ssh -v $remote true"
  exit 1
fi
echo "Connected."
trap 'ssh -o ControlPath="$socket" -O exit "$remote" 2>/dev/null || true' EXIT
rsync_ssh="ssh -o ControlPath=$socket"

if [ "$mode" = upload ]; then
  ssh "${ssh_opts[@]}" "$remote" "mkdir -p '$REMOTE_DIR/data'"
  rsync -av -e "$rsync_ssh" "$here/run_facerhythm.py" "$here/run_facerhythm.sbatch" "$here/submit_all.sh" "$here/cleanup_done.sh" "$remote:$REMOTE_DIR/"
fi


# One session. Returns non-zero if it was not transferred.
transfer_session() {
  local folder="${1%/}" name
  name="$(basename "$folder")"
  if [ "$mode" = upload ]; then
    if [ ! -f "$folder/facerhythm/ROIs.h5" ] || [ ! -f "$folder/facerhythm/params.json" ]; then
      echo "    not prepared (no facerhythm/ROIs.h5 or params.json), skipped"; return 1
    fi
    ssh "${ssh_opts[@]}" "$remote" "mkdir -p '$REMOTE_DIR/data/$name/facerhythm'" || return 1
    rsync -a --partial "${progress[@]}" -e "$rsync_ssh" \
      "$folder/facerhythm/ROIs.h5" "$folder/facerhythm/params.json" \
      "$remote:$REMOTE_DIR/data/$name/facerhythm/" || return 1
    rsync -a --partial "${progress[@]}" -e "$rsync_ssh" \
      "$folder"/cam1-*.avi "$remote:$REMOTE_DIR/data/$name/" || return 1
  else
    mkdir -p "$folder/facerhythm"
    rsync -a "${progress[@]}" -e "$rsync_ssh" \
      "$remote:$REMOTE_DIR/data/$name/facerhythm/facerhythm_results.npz" \
      "$folder/facerhythm/" || { echo "    no results yet"; return 1; }
  fi
}

status_dir="$(mktemp -d)"
start=$(date +%s)
if [ "$jobs" -le 1 ]; then
  progress=(-v --progress)
  for folder in "${sessions[@]}"; do
    name="$(basename "${folder%/}")"
    echo "=== $name"
    transfer_session "$folder" || touch "$status_dir/$name"
  done
else
  # Several sessions at once over the shared connection. Each session's rsync
  # output goes to a log file; one line is printed when a session finishes.
  # rsync 3 can report whole-transfer progress; the Mac's older rsync cannot.
  if rsync --help 2>/dev/null | grep -q -- '--info'; then progress=(-v --info=progress2); else progress=(-v); fi
  log_dir="$here/upload_logs"; mkdir -p "$log_dir"; rm -f "$log_dir"/*.running
  echo "$jobs transfers at a time; per-session logs in $log_dir"
  echo "A status line for each active session is printed every ${STATUS_EVERY:-60} s."

  # Every STATUS_EVERY seconds: one line per active session with the file it
  # is on and, where rsync reports it, bytes sent, percent and rate.
  (
    while sleep "${STATUS_EVERY:-60}"; do
      echo "--- $(date +%H:%M:%S), $(( ($(date +%s) - start) / 60 )) min elapsed, $(ls "$log_dir"/*.done 2>/dev/null | wc -l | tr -d ' ') of ${#sessions[@]} finished"
      for f in "$log_dir"/*.running; do
        [ -e "$f" ] || continue
        n="$(basename "$f" .running)"
        last="$(tail -c 300 "$log_dir/$n.log" 2>/dev/null | tr '\r' '\n' | grep -v '^[[:space:]]*$' | tail -1 | tr -s ' ')"
        echo "    $n: ${last:-starting}"
      done
    done
  ) 2>/dev/null &
  monitor=$!
  for folder in "${sessions[@]}"; do
    name="$(basename "${folder%/}")"
    while [ "$(jobs -rp | grep -v "^$monitor$" | wc -l)" -ge "$jobs" ]; do sleep 1; done
    (
      t0=$(date +%s)
      size=$(du -shL "${folder%/}"/cam1-*.avi 2>/dev/null | tail -1 | cut -f1)
      echo "  start  $name (${size:-?})"
      touch "$log_dir/$name.running"
      trap 'rm -f "$log_dir/$name.running"; touch "$log_dir/$name.done"' EXIT
      if transfer_session "$folder" > "$log_dir/$name.log" 2>&1; then
        echo "  done   $name ($(( $(date +%s) - t0 )) s)"
      else
        touch "$status_dir/$name"
        echo "  FAILED $name (see $log_dir/$name.log)"
      fi
    ) &
  done
  # Wait for the transfers (not the status loop), then stop the status loop
  while [ "$(jobs -rp | grep -v "^$monitor$" | wc -l)" -gt 0 ]; do sleep 1; done
  pkill -P "$monitor" 2>/dev/null || true   # the status loop's sleep
  { kill "$monitor" && wait "$monitor"; } 2>/dev/null || true
  rm -f "$log_dir"/*.done "$log_dir"/*.running
fi
failed=()
for f in "$status_dir"/*; do [ -e "$f" ] && failed+=("$(basename "$f")"); done
rm -rf "$status_dir"

echo
echo "Done: $(( ${#sessions[@]} - ${#failed[@]} )) of ${#sessions[@]} sessions in $(( ($(date +%s) - start) / 60 )) min."
if [ "${#failed[@]}" -gt 0 ]; then printf '  not done: %s\n' "${failed[@]}"; fi
if [ "$mode" = upload ]; then
  echo "Next, on Kempner:  cd $REMOTE_DIR && ./submit_all.sh"
fi
