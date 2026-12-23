#!/bin/bash
#SBATCH --job-name=hrc
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-2%3

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
seeds=(42 43 44)
seed="${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2
run=(python)
if [[ -n "${ARIA_CONTAINER:-}" ]]; then
    export SINGULARITYENV_CUBLAS_WORKSPACE_CONFIG="$CUBLAS_WORKSPACE_CONFIG"
    export SINGULARITYENV_OMP_NUM_THREADS="$OMP_NUM_THREADS"
    run=(singularity exec --nv --cleanenv "$ARIA_CONTAINER" python3 -B)
fi
"${run[@]}" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
"${run[@]}" -m hrc.benchmark train --data "${INPUTS:?}" --output "${RUNS:?}/seed$seed" \
    --config "${RECIPE:-configs/benchmark.json}" --seed "$seed" --device cuda "$@"
