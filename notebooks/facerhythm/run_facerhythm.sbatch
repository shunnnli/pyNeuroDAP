#!/bin/bash
#SBATCH -p kempner # partition
#SBATCH --account=kempner_bsabatini_lab
#SBATCH --job-name=facerhythm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16       # point tracking (OpenCV) runs on CPU threads
#SBATCH --mem=128G
#SBATCH --time=0-08:00:00
#SBATCH -o %j.out # STDOUT
#SBATCH -e %j.err # STDERR
#SBATCH --mail-type END,FAIL
#SBATCH --mail-user shunli@g.harvard.edu

# Run Face Rhythm on one staged session.
#
# Usage (from the folder holding this file and run_facerhythm.py):
#   sbatch run_facerhythm.sbatch /path/to/staged_session
#
# The staged session folder must hold what 00_prepare_inputs.ipynb wrote plus
# the video:
#   cam1-*.avi, facerhythm/ROIs.h5, facerhythm/params.json
# Results land in <staged_session>/facerhythm/analysis_files/.

set -euo pipefail

session_dir="${1:?Usage: sbatch run_facerhythm.sbatch /path/to/staged_session}"
script_dir="${script_dir:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"

# Load modules
module load Mambaforge/23.11.0-fasrc01
module load cuda/12.9.1-fasrc01

# Initialize conda/mamba (needed to properly activate environments in SLURM)
eval "$(conda shell.bash hook)"
mamba_env="${mamba_env:-face_rhythm}"
mamba activate "$mamba_env"

echo "=== Environment ==="
echo "Active mamba env: $CONDA_DEFAULT_ENV"
echo "Python: $(which python) ($(python --version))"
echo "Session: $session_dir"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "No GPU visible"
echo "==================="

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Without set -e here, so the logs are moved even when the run fails
set +e
python "$script_dir/run_facerhythm.py" --session_dir "$session_dir"
status=$?
set -e

# Keep the job logs next to the results
log_dir="$session_dir/facerhythm/slurm_logs"
mkdir -p "$log_dir"
for ext in out err; do
  log="${SLURM_SUBMIT_DIR:-.}/${SLURM_JOB_ID:-none}.$ext"
  [ -f "$log" ] && mv "$log" "$log_dir/"
done

exit $status
