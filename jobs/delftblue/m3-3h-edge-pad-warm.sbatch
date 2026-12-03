#!/bin/bash
# dsc-m3-3h-edge-pad: written by dblue on 2026-11-22 01:01 as
#   dblue new m3-3h-edge-pad-warm.sbatch --name dsc-m3-3h-edge-pad --gpu a100 --cpus 10 --time 24:00:00 --venv piper --dir dsc -- '[ -d data/curation/wav/1666 ] || python scripts/pack_trainset.py unpack /scratch/$USER/dsc-data/x1666-3h-edge.tar --workers 8; python scripts/pad_clips.py m3-3h-edge --seconds 0.3 --workers 8 && AUDIO_DIR=$PWD/data/curation/wav-pad RECIPE=warm WORKERS=8 VAL_EVERY=10 jobs/delftblue_train.sh m3-3h-edge-pad-warm m3-3h-edge-pad --model.num_speakers 3'
# Submit with: dblue submit m3-3h-edge-pad-warm.sbatch
#SBATCH --job-name=dsc-m3-3h-edge-pad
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

[ -d data/curation/wav/1666 ] || python scripts/pack_trainset.py unpack /scratch/$USER/dsc-data/x1666-3h-edge.tar --workers 8; python scripts/pad_clips.py m3-3h-edge --seconds 0.3 --workers 8 && AUDIO_DIR=$PWD/data/curation/wav-pad RECIPE=warm WORKERS=8 VAL_EVERY=10 jobs/delftblue_train.sh m3-3h-edge-pad-warm m3-3h-edge-pad --model.num_speakers 3

echo "end $(date -Is)"
