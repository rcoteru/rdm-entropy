#!/bin/bash
# Run one of the scripts under Slurm: everything after this file is passed on unchanged, the
# script and then its subcommand and options (rdme.runs.cli). As a job array each task does its
# share of the units (from SLURM_ARRAY_TASK_ID / SLURM_ARRAY_TASK_COUNT, indices 0..n-1), and
# the task that finds every part done merges them. Submit from the repository root:
#
#   sbatch --array=0-15 scripts/slurm/run.sbatch scripts/phase_map.py run --system E1 \
#       --map f3det.E.J --dt 0.05 --n-grid 81
#   sbatch scripts/slurm/run.sbatch scripts/phase_map.py bench --tile 64
#
# then plot (anywhere the cache is) with the same options: scripts/phase_map.py plot ...
#
# Only per-job defaults are set here; account, partition and QoS are given at submission
# (sbatch -A ... -p ... -q ...), as is anything below to override. For a GPU:
#
#   sbatch --gres=gpu:1 --constraint=<gpu model> scripts/slurm/run.sbatch ... --device cuda
#
# The caller makes uv available (module load, PATH) and syncs the environment once before
# submitting (uv sync --frozen), so the tasks do not all build it at once. To keep the cache
# on scratch storage, export RDME_CACHE before submitting; sbatch passes it on.
#
# Logs: #SBATCH lines expand no variables, so the default below is ${SCRATCH:-/scratch/$USER}
# for an unset SCRATCH; with SCRATCH elsewhere, give --output=$SCRATCH/rdm-entropy/logs/%x_%A_%a.out
# at submission. Slurm does not create the folder, and without it the job fails with no log:
#
#   mkdir -p "${SCRATCH:-/scratch/$USER}/rdm-entropy/logs"
#
#SBATCH --job-name=rdme
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/%u/rdm-entropy/logs/%x_%A_%a.out

set -euo pipefail

cmd=(uv run --frozen python "$@")
echo "${cmd[*]@Q}"
echo "$(date -Is) $(hostname) job ${SLURM_JOB_ID:-?} task ${SLURM_ARRAY_TASK_ID:-0} of ${SLURM_ARRAY_TASK_COUNT:-1}, ${SLURM_CPUS_PER_TASK:-?} CPUs"

cd "${SLURM_SUBMIT_DIR:-.}"
"${cmd[@]}"
