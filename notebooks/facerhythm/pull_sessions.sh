#!/bin/bash
# Pull prepared sessions from the HMS O2 transfer node onto Kempner.
# Run this ON KEMPNER, from the folder that holds run_facerhythm.sbatch and
# data/. Use it instead of upload_sessions.sh when the copy should go server
# to server (O2 cannot open a connection to Kempner, but Kempner can to O2).
#
#   ./pull_sessions.sh                     every session in prepared_sessions.txt
#   ./pull_sessions.sh --match M431        only sessions whose name contains M431
#                                          (repeat --match for several animals)
#   ./pull_sessions.sh --match M431 --jobs 4
#                                          4 sessions at a time (default 1, max 8)
#   ./pull_sessions.sh --match M431 --jobs 4 --submit
#                                          also submit each session's job as soon
#                                          as its video has arrived. The job deletes
#                                          its video and analysis_files once its
#                                          results file exists (add --keep-files to
#                                          keep them). Pulling pauses while the lab
#                                          has less than --keep-free GB left
#                                          (default 300) and resumes as jobs free space.
#   ./pull_sessions.sh --match M431 --jobs 4 --submit --finish
#                                          as above, then wait for the jobs and copy
#                                          the results back to Neurobio, all in one
#                                          run (this is what run_facerhythm.sh does)
#   ./pull_sessions.sh --match M445 --jobs 4 --submit --finish --redo
#                                          run sessions again that already have
#                                          results (after changing their ROIs)
#   ./pull_sessions.sh --push-results      copy finished facerhythm_results.npz
#                                          back into the session folders on Neurobio
#
# prepared_sessions.txt (written on the Mac by prepare_sessions.py) must sit
# next to this script. Its /Volumes/Neurobio paths are read from
# /n/files/Neurobio on O2. You log in to O2 once (password + Duo).
# Run inside tmux so it survives a dropped connection.

set -euo pipefail

HMS_USER="${HMS_USER:-shl000}"
HMS_HOST="${HMS_HOST:-transfer.rc.hms.harvard.edu}"
NEUROBIO_ROOT="${NEUROBIO_ROOT:-/n/files/Neurobio}"
STATUS_EVERY="${STATUS_EVERY:-60}"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source_host="$HMS_USER@$HMS_HOST"
mac_root="/Volumes/Neurobio"

mode=pull
jobs=1
submit=false
finish=false
cleanup=1
redo=false
keep_free=""
matches=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --push-results) mode=push ;;
    --match) [ "$#" -ge 2 ] || { echo "--match needs a value"; exit 1; }; matches+=("$2"); shift ;;
    --submit) submit=true ;;
    --finish) finish=true ;;
    --keep-files) cleanup=0 ;;
    --redo) redo=true ;;
    --keep-free) [ "$#" -ge 2 ] || { echo "--keep-free needs a number of GB"; exit 1; }; keep_free="$2"; shift ;;
    --jobs) [ "$#" -ge 2 ] || { echo "--jobs needs a number"; exit 1; }; jobs="$2"; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
  shift
done
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] && [ "$jobs" -le 8 ] || { echo "--jobs must be a number from 1 to 8"; exit 1; }

# Space check is on by default with --submit (300 GB), off otherwise
if [ -z "$keep_free" ]; then keep_free=$([ "$submit" = true ] && echo 300 || echo 0); fi
[[ "$keep_free" =~ ^[0-9]+$ ]] || { echo "--keep-free must be a whole number of GB"; exit 1; }

# GB the lab can still write here: the group's Lustre quota if there is one,
# else the free space of the filesystem. Prints nothing if neither is known.
free_gb() {
  if [ -n "${FREE_GB_CMD:-}" ]; then eval "$FREE_GB_CMD"; return; fi
  local mount group line
  mount="$(df -P "$here" | awk 'NR==2 {print $6}')"
  group="$(stat -c %G "$here" 2>/dev/null)"
  if command -v lfs >/dev/null 2>&1 && [ -n "$group" ]; then
    # kbytes used and hard limit are fields 2 and 4 of the quota line
    line="$(lfs quota -q -g "$group" "$mount" 2>/dev/null | tr '\n' ' ' | tr -d '*')"
    if [ -n "$line" ]; then
      echo "$line" | awk '{ if ($4 > 0) printf "%d\n", ($4 - $2) / 1048576 }'
      return
    fi
  fi
  df -Pk "$here" | awk 'NR==2 {printf "%d\n", $4 / 1048576}'
}

# Wait until at least keep_free GB can still be written
wait_for_space() {
  [ "$keep_free" -gt 0 ] || return 0
  local free waited=false
  while true; do
    free="$(free_gb)"
    if [ -z "$free" ]; then echo "  (free space unknown; not pausing)"; keep_free=0; return 0; fi
    if [ "$free" -ge "$keep_free" ]; then
      [ "$waited" = true ] && echo "  space is back ($free GB free), pulling again"
      return 0
    fi
    [ "$waited" = false ] && echo "  paused: $free GB free, waiting for $keep_free GB (jobs free space as they finish)"
    waited=true
    sleep "${SPACE_POLL:-120}"
  done
}

# Submit one session's job unless it has results or a job already in the queue
submit_session() {
  local name="$1" dir="$here/data/$1" job
  if [ -s "$dir/facerhythm/submitted_job" ] \
     && squeue -h -j "$(cat "$dir/facerhythm/submitted_job")" 2>/dev/null | grep -q .; then
    echo "job $(cat "$dir/facerhythm/submitted_job") already in queue"; return 0
  fi
  # Memory: the spectrogram step needs about 5x the spectrogram's size, which
  # grows with video length. 128 GB covers videos up to ~17 GB; longer ones
  # (they were killed with OUT_OF_MEMORY at 128 GB) get 12 GB per GB of video,
  # up to 240 GB, the most the kempner partition allows per GPU.
  local video_gb mem=128 extra=() note=''
  video_gb=$(du -cm "$dir"/cam1-*.avi 2>/dev/null | tail -1 | awk '{print int($1 / 1024)}')
  if [ "${video_gb:-0}" -ge 18 ]; then mem=$((video_gb * 12)); [ "$mem" -gt 240 ] && mem=240; note=", ${mem} GB memory"; fi
  # A previous job that got as far as the spectrograms has its point tracking
  # saved: start from there instead of tracking again (the slowest step).
  if [ -s "$dir/facerhythm/analysis_files/PointTracker.h5" ] \
     && grep -qs 'Computing spectrograms' "$dir"/facerhythm/slurm_logs/*.err; then
    extra=(--steps VQT TCA); note="$note, reusing saved point tracking"
  fi
  job=$(cd "$here" && sbatch --parsable --job-name="fr-${name:0:20}" --mail-type=FAIL --mem="${mem}G" \
          --export=ALL,FR_CLEANUP=$cleanup run_facerhythm.sbatch "$dir" ${extra[@]+"${extra[@]}"}) || return 1
  echo "$job" > "$dir/facerhythm/submitted_job"
  echo "job $job submitted$note"
}

list="$here/prepared_sessions.txt"
[ -f "$list" ] || { echo "$list not found. Copy it here from the Mac."; exit 1; }
sessions=()
selected=()   # every matching session, including ones that already have results
while IFS= read -r line; do
  [ -n "$line" ] || continue
  line="${line%/}"
  case "$line" in "$mac_root"/*) line="$NEUROBIO_ROOT${line#"$mac_root"}" ;; esac
  name="$(basename "$line")"
  keep=true
  if [ "${#matches[@]}" -gt 0 ]; then
    keep=false
    for m in "${matches[@]}"; do [[ "$name" == *"$m"* ]] && keep=true; done
  fi
  [ "$keep" = true ] && selected+=("$line")
  # A finished session is not pulled again (its video may have been cleaned up)
  if [ "$keep" = true ] && [ "$mode" = pull ] && [ -s "$here/data/$name/facerhythm/facerhythm_results.npz" ]; then
    if [ "$redo" = true ]; then
      # --redo: run again (e.g. after the ROIs changed). The old results are
      # kept as facerhythm_results.previous.npz until the new run replaces them.
      mv -f "$here/data/$name/facerhythm/facerhythm_results.npz" "$here/data/$name/facerhythm/facerhythm_results.previous.npz"
      rm -rf "$here/data/$name/facerhythm/analysis_files"
      echo "  redo, old results set aside: $name"
    else
      echo "  has results, not pulled again: $name"; keep=false
    fi
  fi
  [ "$keep" = true ] && sessions+=("$line")
done < "$list"
[ "${#selected[@]}" -gt 0 ] || { echo "No session matches."; exit 1; }
if [ "${#sessions[@]}" -eq 0 ] && [ "$finish" = false ]; then echo "No session left to do."; exit 0; fi
if [ "$submit" = true ]; then
  [ -f "$here/run_facerhythm.sbatch" ] && [ -f "$here/run_facerhythm.py" ] || { echo "run_facerhythm.sbatch / .py not found in $here"; exit 1; }
  command -v sbatch >/dev/null 2>&1 || { echo "sbatch not found; run this on Kempner"; exit 1; }
fi
echo "${#sessions[@]} sessions, mode: $mode, source: $source_host:$NEUROBIO_ROOT, here: $here"

# One shared connection to O2, closed when the script exits
sock_dir="$(mktemp -d)"
socket="$sock_dir/s"
ssh_opts=(-o ControlMaster=auto -o ControlPath="$socket" -o ControlPersist=24h -o ServerAliveInterval=60 -o ServerAliveCountMax=5)
status_dir="$(mktemp -d)"
cleanup() {
  ssh -o ControlPath="$socket" -O exit "$source_host" 2>/dev/null || true
  rm -rf "$sock_dir" "$status_dir"
}
trap cleanup EXIT
echo "Connecting to $source_host (expect a password and Duo prompt)..."
if ! ssh -o ConnectTimeout=20 "${ssh_opts[@]}" "$source_host" true; then
  echo "Could not log in to $source_host."; exit 1
fi
echo "Connected."
rsync_ssh="ssh -o ControlPath=$socket"

# -s keeps the spaces in the Neurobio path intact on the O2 side.
# -rt (not -a): do not carry over owner/group, so files land in the lab group
# and count against the right quota.
rsync_base=(rsync -rt -s --partial -e "$rsync_ssh")
if rsync --help 2>/dev/null | grep -q -- '--info'; then progress=(-v --info=progress2); else progress=(-v); fi

# One session. Returns non-zero if it was not transferred.
transfer_session() {
  local folder="$1" name
  name="$(basename "$folder")"
  if [ "$mode" = pull ]; then
    mkdir -p "$here/data/$name/facerhythm"
    "${rsync_base[@]}" "${progress[@]}" \
      "$source_host:$folder/facerhythm/ROIs.h5" "$source_host:$folder/facerhythm/params.json" \
      "$here/data/$name/facerhythm/" || return 1
    "${rsync_base[@]}" "${progress[@]}" \
      "$source_host:$folder/cam1-*.avi" "$here/data/$name/" || return 1
  else
    local result="$here/data/$name/facerhythm/facerhythm_results.npz"
    [ -s "$result" ] || { echo "    no results yet"; return 1; }
    "${rsync_base[@]}" "${progress[@]}" "$result" "$source_host:$folder/facerhythm/" || return 1
  fi
}

start=$(date +%s)
log_dir="$here/transfer_logs"; mkdir -p "$log_dir"; rm -f "$log_dir"/*.running "$log_dir"/*.done
echo "$jobs transfers at a time; per-session logs in $log_dir"
if [ "$mode" = pull ]; then
  [ "$submit" = true ] && echo "Each session's job is submitted when its video arrives; jobs $([ "$cleanup" = 1 ] && echo 'delete their video and intermediates when done' || echo 'keep all files')."
  [ "$keep_free" -gt 0 ] && echo "Pulling pauses below $keep_free GB free (now: $(free_gb) GB)."
fi
echo "A status line for each active session is printed every $STATUS_EVERY s."

# Status loop: one line per active session with bytes received, percent, rate
(
  while sleep "$STATUS_EVERY"; do
    echo "--- $(date +%H:%M:%S), $(( ($(date +%s) - start) / 60 )) min elapsed, $(ls "$log_dir"/*.done 2>/dev/null | wc -l | tr -d ' ') of ${#sessions[@]} finished, $(du -sh "$here/data" 2>/dev/null | cut -f1) in data/"
    for f in "$log_dir"/*.running; do
      [ -e "$f" ] || continue
      n="$(basename "$f" .running)"
      last="$(tail -c 300 "$log_dir/$n.log" 2>/dev/null | tr '\r' '\n' | grep -v '^[[:space:]]*$' | tail -1 | tr -s ' ')"
      echo "    $n: ${last:-starting}"
    done
  done
) 2>/dev/null &
monitor=$!

for folder in ${sessions[@]+"${sessions[@]}"}; do
  name="$(basename "$folder")"
  while [ "$(jobs -rp | grep -v "^$monitor$" | wc -l)" -ge "$jobs" ]; do sleep 1; done
  [ "$mode" = pull ] && wait_for_space
  (
    t0=$(date +%s)
    echo "  start  $name"
    touch "$log_dir/$name.running"
    trap 'rm -f "$log_dir/$name.running"; touch "$log_dir/$name.done"' EXIT
    if transfer_session "$folder" > "$log_dir/$name.log" 2>&1; then
      size=$(du -shc "$here/data/$name"/cam1-*.avi 2>/dev/null | tail -1 | cut -f1)
      note=""
      if [ "$submit" = true ] && [ "$mode" = pull ]; then
        if out="$(submit_session "$name" 2>&1)"; then
          note=", $(echo "$out" | tail -n 1)"
        else
          note=", SUBMIT FAILED: $(echo "$out" | tail -n 1 | cut -c1-100)"; touch "$status_dir/$name"
        fi
      fi
      echo "  done   $name (${size:-?}, $(( $(date +%s) - t0 )) s$note)"
    else
      touch "$status_dir/$name"
      echo "  FAILED $name: $(tail -n 1 "$log_dir/$name.log" | cut -c1-120)"
    fi
  ) &
done
while [ "$(jobs -rp | grep -v "^$monitor$" | wc -l)" -gt 0 ]; do sleep 1; done
pkill -P "$monitor" 2>/dev/null || true   # the status loop's sleep
{ kill "$monitor" && wait "$monitor"; } 2>/dev/null || true
rm -f "$log_dir"/*.done "$log_dir"/*.running

failed=()
for f in "$status_dir"/*; do [ -e "$f" ] && failed+=("$(basename "$f")"); done

echo
echo "Done: $(( ${#sessions[@]} - ${#failed[@]} )) of ${#sessions[@]} sessions in $(( ($(date +%s) - start) / 60 )) min."
if [ "${#failed[@]}" -gt 0 ]; then printf '  not done: %s\n' "${failed[@]}"; fi
if [ "$mode" = pull ] && [ "$finish" = true ]; then
  : # continues below
elif [ "$mode" = pull ] && [ "$submit" = true ]; then
  echo "Jobs are running; check with:  squeue -u \$USER    When they finish:  ./pull_sessions.sh --push-results"
elif [ "$mode" = pull ]; then
  echo "Next:  ./submit_all.sh"
fi

# ----------------------------------------------------------------------------
# --finish: wait for the jobs of the selected sessions, then push results
# ----------------------------------------------------------------------------
[ "$mode" = pull ] && [ "$finish" = true ] || exit 0

# Prints "<with results> <job in queue> <neither>" for the selected sessions
job_counts() {
  local n_done=0 n_queue=0 n_other=0 folder dir
  for folder in "${selected[@]}"; do
    dir="$here/data/$(basename "$folder")/facerhythm"
    if [ -s "$dir/facerhythm_results.npz" ]; then n_done=$((n_done + 1))
    elif [ -s "$dir/submitted_job" ] && squeue -h -j "$(cat "$dir/submitted_job")" 2>/dev/null | grep -q .; then n_queue=$((n_queue + 1))
    else n_other=$((n_other + 1)); fi
  done
  echo "$n_done $n_queue $n_other"
}

echo
echo "Waiting for jobs (checked every ${JOB_POLL:-120} s; a line is printed when something changes)..."
last=""
while true; do
  counts="$(job_counts)"
  read -r n_done n_queue n_other <<< "$counts"
  if [ "$counts" != "$last" ]; then
    echo "--- $(date +%H:%M:%S), $(( ($(date +%s) - start) / 60 )) min elapsed: $n_done of ${#selected[@]} have results, $n_queue queued or running, $n_other failed or not submitted"
    last="$counts"
  fi
  [ "$n_queue" -eq 0 ] && break
  sleep "${JOB_POLL:-120}"
done

echo
echo "Copying results back to $source_host:$NEUROBIO_ROOT ..."
if ! ssh -o ConnectTimeout=20 "${ssh_opts[@]}" "$source_host" true; then
  echo "The connection to $source_host was lost. Results are safe here; push them with:"
  echo "  ./pull_sessions.sh --push-results"
  exit 1
fi
pushed=0; push_failed=(); no_results=()
for folder in "${selected[@]}"; do
  name="$(basename "$folder")"
  result="$here/data/$name/facerhythm/facerhythm_results.npz"
  if [ ! -s "$result" ]; then no_results+=("$name"); continue; fi
  if "${rsync_base[@]}" "$result" "$source_host:$folder/facerhythm/" > "$log_dir/$name.push.log" 2>&1; then
    pushed=$((pushed + 1))
  else
    push_failed+=("$name")
  fi
done

echo
echo "Finished in $(( ($(date +%s) - start) / 60 )) min: results of $pushed of ${#selected[@]} sessions are on Neurobio."
if [ "${#push_failed[@]}" -gt 0 ]; then
  printf '  results not copied back (retry with ./pull_sessions.sh --push-results): %s\n' "${push_failed[@]}"
fi
if [ "${#no_results[@]}" -gt 0 ]; then
  printf '  no results (see data/<session>/facerhythm/slurm_logs, or *.err here): %s\n' "${no_results[@]}"
  echo "  Rerunning the same command retries these sessions."
fi
[ "${#push_failed[@]}" -eq 0 ] && [ "${#no_results[@]}" -eq 0 ]
