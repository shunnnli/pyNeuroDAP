#!/bin/bash
# Upload prepared sessions to Kempner, or download their results.
#
#   ./upload_sessions.sh                 upload every session in prepared_sessions.txt
#   ./upload_sessions.sh SESSION ...     upload these session folders
#   ./upload_sessions.sh --download      download facerhythm_results.npz for the sessions
#
# Each session ends up as <REMOTE_DIR>/data/<session>/ holding the video and
# facerhythm/{ROIs.h5,params.json}. The run scripts go to <REMOTE_DIR>/.
# You log in once (password + 2FA); every transfer reuses that connection.

set -euo pipefail

REMOTE_USER="${REMOTE_USER:-shunnnli}"
REMOTE_HOST="${REMOTE_HOST:-login.rc.fas.harvard.edu}"
REMOTE_DIR="${REMOTE_DIR:-/n/holylabs/LABS/bsabatini_lab/Users/shunnnli/facerhythm}"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
remote="$REMOTE_USER@$REMOTE_HOST"

mode=upload
if [ "${1:-}" = "--download" ]; then mode=download; shift; fi

sessions=()
if [ "$#" -gt 0 ]; then
  sessions=("$@")
else
  list="$here/prepared_sessions.txt"
  [ -f "$list" ] || { echo "No sessions given and $list not found. Run prepare_sessions.py first."; exit 1; }
  while IFS= read -r line; do [ -n "$line" ] && sessions+=("$line"); done < "$list"
fi
echo "${#sessions[@]} sessions, mode: $mode, remote: $remote:$REMOTE_DIR"

# One shared connection, closed when the script exits
socket="$HOME/.ssh/facerhythm-%r@%h-%p"
ssh_opts=(-o ControlMaster=auto -o ControlPath="$socket" -o ControlPersist=4h)
ssh "${ssh_opts[@]}" "$remote" true
trap 'ssh -o ControlPath="$socket" -O exit "$remote" 2>/dev/null || true' EXIT
rsync_ssh="ssh -o ControlPath=$socket"

failed=()
if [ "$mode" = upload ]; then
  ssh "${ssh_opts[@]}" "$remote" "mkdir -p '$REMOTE_DIR/data'"
  rsync -av -e "$rsync_ssh" "$here/run_facerhythm.py" "$here/run_facerhythm.sbatch" "$here/submit_all.sh" "$remote:$REMOTE_DIR/"
fi

for folder in "${sessions[@]}"; do
  folder="${folder%/}"
  name="$(basename "$folder")"
  echo "=== $name"
  if [ "$mode" = upload ]; then
    if [ ! -f "$folder/facerhythm/ROIs.h5" ] || [ ! -f "$folder/facerhythm/params.json" ]; then
      echo "    not prepared (no facerhythm/ROIs.h5 or params.json), skipped"; failed+=("$name"); continue
    fi
    ssh "${ssh_opts[@]}" "$remote" "mkdir -p '$REMOTE_DIR/data/$name/facerhythm'"
    rsync -av --partial --progress -e "$rsync_ssh" \
      "$folder/facerhythm/ROIs.h5" "$folder/facerhythm/params.json" \
      "$remote:$REMOTE_DIR/data/$name/facerhythm/" || { failed+=("$name"); continue; }
    rsync -av --partial --progress -e "$rsync_ssh" \
      "$folder"/cam1-*.avi "$remote:$REMOTE_DIR/data/$name/" || { failed+=("$name"); continue; }
  else
    mkdir -p "$folder/facerhythm"
    rsync -av -e "$rsync_ssh" \
      "$remote:$REMOTE_DIR/data/$name/facerhythm/facerhythm_results.npz" \
      "$folder/facerhythm/" || { echo "    no results yet"; failed+=("$name"); }
  fi
done

echo
echo "Done: $(( ${#sessions[@]} - ${#failed[@]} )) of ${#sessions[@]} sessions."
if [ "${#failed[@]}" -gt 0 ]; then printf '  not done: %s\n' "${failed[@]}"; fi
if [ "$mode" = upload ]; then
  echo "Next, on Kempner:  cd $REMOTE_DIR && ./submit_all.sh"
fi
