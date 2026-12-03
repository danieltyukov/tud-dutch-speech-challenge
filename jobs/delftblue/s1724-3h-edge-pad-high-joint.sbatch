#!/bin/bash
# dsc-s1724-3h-high-joint: written by dblue on 2026-11-22 03:13 as
#   dblue new s1724-3h-edge-pad-high-joint.sbatch --name dsc-s1724-3h-high-joint --gpu a100 --cpus 10 --time 24:00:00 --venv piper --dir dsc -- 'ls runs/s1724-3h-edge-pad-high/lightning_logs/version_*/checkpoints/last.ckpt; AUDIO_DIR=$PWD/data/curation/wav-pad RECIPE=warm DECODER=high WORKERS=8 VAL_EVERY=20 jobs/delftblue_train.sh s1724-3h-edge-pad-high s1724-3h-edge-pad --model.train_decoder_only false'
# Submit with: dblue submit s1724-3h-edge-pad-high-joint.sbatch
#SBATCH --job-name=dsc-s1724-3h-high-joint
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

ls runs/s1724-3h-edge-pad-high/lightning_logs/version_*/checkpoints/last.ckpt; AUDIO_DIR=$PWD/data/curation/wav-pad RECIPE=warm DECODER=high WORKERS=8 VAL_EVERY=20 jobs/delftblue_train.sh s1724-3h-edge-pad-high s1724-3h-edge-pad --model.train_decoder_only false

echo "end $(date -Is)"
