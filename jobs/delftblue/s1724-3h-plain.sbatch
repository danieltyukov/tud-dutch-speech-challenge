#!/bin/bash
# dsc-s1724-3h-plain: written by dblue on 2026-11-16 12:59 as
#   dblue new s1724-3h-plain.sbatch --name dsc-s1724-3h-plain --gpu a100 --cpus 10 --time 24:00:00 --venv piper --dir dsc -- 'RECIPE=plain WORKERS=8 VAL_EVERY=20 jobs/delftblue_train.sh s1724-3h-plain s1724-3h'
# Submit with: dblue submit s1724-3h-plain.sbatch
#SBATCH --job-name=dsc-s1724-3h-plain
#SBATCH --account=Education-EEMCS-MSc-EE
#SBATCH --partition=gpu-a100
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=7800M
#SBATCH --output=/scratch/%u/logs/%x-%j.out

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR="/scratch/$USER/.uv-cache" UV_LINK_MODE=copy PYTHONUNBUFFERED=1
source "$HOME/venvs/piper/bin/activate"
cd "/scratch/$USER/dsc"
echo "node $(hostname -s)  job $SLURM_JOB_ID  cores $SLURM_CPUS_PER_TASK  gpus ${CUDA_VISIBLE_DEVICES:-none}  start $(date -Is)"
nvidia-smi -L

RECIPE=plain WORKERS=8 VAL_EVERY=20 jobs/delftblue_train.sh s1724-3h-plain s1724-3h

echo "end $(date -Is)"
