#!/bin/bash
# Submit one Face Rhythm job per uploaded session. Run on Kempner, from the
# folder holding run_facerhythm.sbatch and data/.
#
#   ./submit_all.sh            sessions that have inputs and no results yet
#   ./submit_all.sh --force    every session with inputs, even if results exist
#   ./submit_all.sh --dry-run  only list what would be submitted

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

force=false; dry=false
for arg in "$@"; do
  case "$arg" in
    --force) force=true ;;
    --dry-run) dry=true ;;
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
  if [ "$dry" = true ]; then
    echo "would submit:        $name"
  else
    job=$(sbatch --parsable --job-name="fr-${name:0:20}" run_facerhythm.sbatch "$PWD/$dir")
    echo "submitted $job:   $name"
  fi
  n=$((n + 1))
done
echo "$n sessions $([ "$dry" = true ] && echo 'would be submitted' || echo 'submitted'). Check with: squeue -u \$USER"
