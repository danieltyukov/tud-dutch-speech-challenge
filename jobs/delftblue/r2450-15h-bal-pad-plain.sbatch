#!/bin/bash
# dsc-r2450-15h-bal: written by dblue on 2026-11-22 03:13 as
#   dblue new r2450-15h-bal-pad-plain.sbatch --name dsc-r2450-15h-bal --gpu a100 --cpus 10 --time 24:00:00 --venv piper --dir dsc -- '[ -f data/piper/r2450-15h-bal/metadata.csv ] || python scripts/pack_trainset.py unpack /scratch/$USER/dsc-data/r2450-15h-bal.tar --audio wav-sidon --workers 8; python scripts/pad_clips.py r2450-15h-bal --src wav-sidon --dst wav-sidon-pad --seconds 0.3 --workers 8; AUDIO_DIR=$PWD/data/curation/wav-sidon-pad RECIPE=plain WORKERS=8 VAL_EVERY=5 jobs/delftblue_train.sh r2450-15h-bal-pad-plain r2450-15h-bal-pad'
# Submit with: dblue submit r2450-15h-bal-pad-plain.sbatch
#SBATCH --job-name=dsc-r2450-15h-bal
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

[ -f data/piper/r2450-15h-bal/metadata.csv ] || python scripts/pack_trainset.py unpack /scratch/$USER/dsc-data/r2450-15h-bal.tar --audio wav-sidon --workers 8; python scripts/pad_clips.py r2450-15h-bal --src wav-sidon --dst wav-sidon-pad --seconds 0.3 --workers 8; AUDIO_DIR=$PWD/data/curation/wav-sidon-pad RECIPE=plain WORKERS=8 VAL_EVERY=5 jobs/delftblue_train.sh r2450-15h-bal-pad-plain r2450-15h-bal-pad

echo "end $(date -Is)"
