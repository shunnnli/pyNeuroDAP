#!/bin/bash
# Free space on Kempner after jobs finish. Run from the folder holding data/.
# Only touches sessions that already have facerhythm_results.npz.
#
#   ./cleanup_done.sh              list what would be deleted, and its size
#   ./cleanup_done.sh --delete     delete the uploaded videos of finished sessions
#   ./cleanup_done.sh --delete --analysis
#                                  also delete facerhythm/analysis_files (the large
#                                  PointTracker / VQT / TCA files; without them a
#                                  rerun of VQT or TCA needs the video again)
#
# Download results first:  ./upload_sessions.sh --download   (on the Mac)

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

delete=false; analysis=false
for arg in "$@"; do
  case "$arg" in
    --delete) delete=true ;;
    --analysis) analysis=true ;;
    *) echo "Unknown option: $arg"; exit 1 ;;
  esac
done

n=0; pending=0
for dir in data/*/; do
  dir="${dir%/}"
  name="$(basename "$dir")"
  if [ ! -s "$dir/facerhythm/facerhythm_results.npz" ]; then
    pending=$((pending + 1)); continue
  fi
  targets=()
  for v in "$dir"/cam1-*.avi; do [ -e "$v" ] && targets+=("$v"); done
  if [ "$analysis" = true ] && [ -d "$dir/facerhythm/analysis_files" ]; then
    targets+=("$dir/facerhythm/analysis_files")
  fi
  [ "${#targets[@]}" -gt 0 ] || continue
  size=$(du -shc "${targets[@]}" | tail -1 | cut -f1)
  if [ "$delete" = true ]; then
    rm -rf -- "${targets[@]}"
    echo "deleted $size:  $name"
  else
    echo "would delete $size:  $name"
  fi
  n=$((n + 1))
done
echo "$n finished sessions $([ "$delete" = true ] && echo 'cleaned' || echo 'can be cleaned (add --delete)'); $pending sessions without results were left alone."
