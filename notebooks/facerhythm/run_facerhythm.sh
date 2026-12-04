#!/bin/bash
# Face Rhythm for whole animals, start to finish. Run ON KEMPNER, in tmux, from
# the folder holding this file, run_facerhythm.sbatch and prepared_sessions.txt.
#
#   ./run_facerhythm.sh --animal M445            one animal
#   ./run_facerhythm.sh --animal M445 --animal SL433
#   ./run_facerhythm.sh --all                    every prepared session
#   ./run_facerhythm.sh --status                 where each animal stands; changes nothing
#
# For the chosen sessions it:
#   1. pulls video + ROIs + params from Neurobio via the O2 transfer node,
#      several sessions at a time (--jobs N, default 4, max 8)
#   2. submits each session's SLURM job as soon as its video has arrived, so
#      sessions run in parallel on the cluster
#   3. lets each job delete its video and intermediate files once its results
#      file exists (--keep-files keeps them), and pauses pulling while the lab
#      has less than 300 GB left (--keep-free GB)
#   4. waits for the jobs and copies every facerhythm_results.npz back into
#      the session folder on Neurobio
# You log in to O2 once at the start. Rerunning the same command is safe: it
# skips finished sessions and retries failed ones.
#
# Other options:  --no-wait   stop after submitting (push results later with
#                             ./pull_sessions.sh --push-results)
#                 --redo      run sessions again that already have results
#                             (after changing ROIs and re-preparing on the Mac;
#                             copy the new prepared_sessions.txt here first)

set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
list="$here/prepared_sessions.txt"
[ -f "$list" ] || { echo "$list not found. Copy it here from the Mac."; exit 1; }

animals=(); all=false; status=false; wait_jobs=true; jobs=4; pass=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --animal) [ "$#" -ge 2 ] || { echo "--animal needs a name"; exit 1; }; animals+=("$2"); shift ;;
    --all) all=true ;;
    --status) status=true ;;
    --no-wait) wait_jobs=false ;;
    --jobs) [ "$#" -ge 2 ] || { echo "--jobs needs a number"; exit 1; }; jobs="$2"; shift ;;
    --keep-files) pass+=(--keep-files) ;;
    --redo) pass+=(--redo) ;;
    --keep-free) [ "$#" -ge 2 ] || { echo "--keep-free needs a number of GB"; exit 1; }; pass+=(--keep-free "$2"); shift ;;
    -h|--help) sed -n '2,28p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $1 (see --help)"; exit 1 ;;
  esac
  shift
done

# Session names look like <date>-<animal>-<task>_g0
animal_of() { basename "$1" | cut -d- -f2; }

if [ "$status" = true ]; then
  printf '%-10s %8s %8s %8s %8s %8s\n' animal sessions results in-queue staged waiting
  for a in $(while IFS= read -r l; do [ -n "$l" ] && animal_of "$l"; done < "$list" | sort -u); do
    n=0; r=0; q=0; s=0
    while IFS= read -r l; do
      [ -n "$l" ] && [ "$(animal_of "$l")" = "$a" ] || continue
      n=$((n + 1)); d="$here/data/$(basename "${l%/}")"
      if [ -s "$d/facerhythm/facerhythm_results.npz" ]; then r=$((r + 1))
      elif [ -s "$d/facerhythm/submitted_job" ] && squeue -h -j "$(cat "$d/facerhythm/submitted_job")" 2>/dev/null | grep -q .; then q=$((q + 1))
      elif ls "$d"/cam1-*.avi >/dev/null 2>&1; then s=$((s + 1)); fi
    done < "$list"
    printf '%-10s %8d %8d %8d %8d %8d\n' "$a" "$n" "$r" "$q" "$s" "$((n - r - q - s))"
  done
  echo "staged = video here but no job in the queue and no results (not submitted, or the job failed)"
  exit 0
fi

args=(--jobs "$jobs" --submit)
[ "$wait_jobs" = true ] && args+=(--finish)
if [ "$all" = true ]; then
  [ "${#animals[@]}" -eq 0 ] || { echo "Use --all or --animal, not both."; exit 1; }
else
  [ "${#animals[@]}" -gt 0 ] || { echo "Give --animal NAME (or --all, or --status). See --help."; exit 1; }
  for a in "${animals[@]}"; do
    grep -q -- "-$a-" "$list" || { echo "No prepared session for animal '$a'. Animals: $(while IFS= read -r l; do [ -n "$l" ] && animal_of "$l"; done < "$list" | sort -u | tr '\n' ' ')"; exit 1; }
    args+=(--match "-$a-")
  done
fi
exec "$here/pull_sessions.sh" "${args[@]}" ${pass[@]+"${pass[@]}"}
