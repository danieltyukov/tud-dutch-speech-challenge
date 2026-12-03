#!/bin/bash
# dsc-r496-from1724: written by dblue on 2026-11-27 14:20 as
#   dblue new r496-v2-pad-from1724.sbatch --name dsc-r496-from1724 --gpu a100 --cpus 10 --time 24:00:00 --venv piper --dir dsc -- 'AUDIO_DIR=$PWD/data/curation/wav-sidon-pad RECIPE=plain CKPT=$PWD/checkpoints/r1724-3h-same/last.ckpt WORKERS=8 VAL_EVERY=20 jobs/delftblue_train.sh r496-v2-pad-from1724 r496-v2-pad'
# Submit with: dblue submit r496-v2-pad-from1724.sbatch
#SBATCH --job-name=dsc-r496-from1724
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

AUDIO_DIR=$PWD/data/curation/wav-sidon-pad RECIPE=plain CKPT=$PWD/checkpoints/r1724-3h-same/last.ckpt WORKERS=8 VAL_EVERY=20 jobs/delftblue_train.sh r496-v2-pad-from1724 r496-v2-pad

echo "end $(date -Is)"
