#!/bin/bash
# Submit one Face Rhythm job per uploaded session. Run on Kempner, from the
# folder holding run_facerhythm.sbatch and data/.
#
#   ./submit_all.sh            sessions that have inputs and no results yet
#   ./submit_all.sh --force    every session with inputs, even if results exist
#   ./submit_all.sh --dry-run  only list what would be submitted
#   ./submit_all.sh --cleanup  each job deletes its video and analysis_files
#                              once its results file exists

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

force=false; dry=false; cleanup=0
for arg in "$@"; do
  case "$arg" in
    --force) force=true ;;
    --dry-run) dry=true ;;
    --cleanup) cleanup=1 ;;
    *) echo "Unknown option: $arg"; exit 1 ;;
  esac
done

n=0
for dir in data/*/; do
  dir="${dir%/}"
  name="$(basename "$dir")"
  if [ ! -f "$dir/facerhythm/ROIs.h5" ] || [ ! -f "$dir/facerhythm/params.json" ]; then
    echo "skip (no inputs):    $name"; continue
  fi
  if ! ls "$dir"/cam1-*.avi >/dev/null 2>&1; then
    echo "skip (no video):     $name"; continue
  fi
  if [ -f "$dir/facerhythm/facerhythm_results.npz" ] && [ "$force" = false ]; then
    echo "skip (has results):  $name"; continue
  fi
  if [ -s "$dir/facerhythm/submitted_job" ] && [ "$force" = false ] \
     && squeue -h -j "$(cat "$dir/facerhythm/submitted_job")" 2>/dev/null | grep -q .; then
    echo "skip (job in queue): $name"; continue
  fi
  if [ "$dry" = true ]; then
    echo "would submit:        $name"
  else
    job=$(sbatch --parsable --job-name="fr-${name:0:20}" --export=ALL,FR_CLEANUP=$cleanup run_facerhythm.sbatch "$PWD/$dir")
    echo "$job" > "$dir/facerhythm/submitted_job"
    echo "submitted $job:   $name"
  fi
  n=$((n + 1))
done
echo "$n sessions $([ "$dry" = true ] && echo 'would be submitted' || echo 'submitted'). Check with: squeue -u \$USER"
