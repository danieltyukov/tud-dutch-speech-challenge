#!/bin/bash
# dsc-s1724-3h-high: written by dblue on 2026-11-22 01:48 as
#   dblue new s1724-3h-edge-pad-high.sbatch --name dsc-s1724-3h-high --gpu a100 --cpus 10 --time 24:00:00 --venv piper --dir dsc -- 'V=$(ls -t runs/s1724-3h-edge-pad-plain/lightning_logs/version_*/checkpoints/last.ckpt | head -1); export AUDIO_DIR=$PWD/data/curation/wav-pad RECIPE=warm DECODER=high WORKERS=8 VAL_EVERY=20 CKPT=$PWD/$V DEC_CKPT="$PWD/checkpoints/en_US-lessac-high/epoch=2218-step=838782.ckpt"; BUDGET=00:08:00:00 jobs/delftblue_train.sh s1724-3h-edge-pad-high s1724-3h-edge-pad --model.train_decoder_only true && BUDGET=00:14:30:00 jobs/delftblue_train.sh s1724-3h-edge-pad-high s1724-3h-edge-pad --model.train_decoder_only false'
# Submit with: dblue submit s1724-3h-edge-pad-high.sbatch
#SBATCH --job-name=dsc-s1724-3h-high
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

V=$(ls -t runs/s1724-3h-edge-pad-plain/lightning_logs/version_*/checkpoints/last.ckpt | head -1); export AUDIO_DIR=$PWD/data/curation/wav-pad RECIPE=warm DECODER=high WORKERS=8 VAL_EVERY=20 CKPT=$PWD/$V DEC_CKPT="$PWD/checkpoints/en_US-lessac-high/epoch=2218-step=838782.ckpt"; BUDGET=00:08:00:00 jobs/delftblue_train.sh s1724-3h-edge-pad-high s1724-3h-edge-pad --model.train_decoder_only true && BUDGET=00:14:30:00 jobs/delftblue_train.sh s1724-3h-edge-pad-high s1724-3h-edge-pad --model.train_decoder_only false

echo "end $(date -Is)"
