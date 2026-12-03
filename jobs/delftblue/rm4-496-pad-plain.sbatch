#!/bin/bash
# dsc-rm4-496: written by dblue on 2026-11-30 10:02 as
#   dblue new rm4-496-pad-plain.sbatch --name dsc-rm4-496 --gpu a100 --cpus 10 --time 24:00:00 --venv piper --dir dsc -- 'AUDIO_DIR=$PWD/data/curation/wav-sidon-pad RECIPE=plain CKPT=$PWD/checkpoints/rm4-v2/last.ckpt WORKERS=8 VAL_EVERY=20 BUDGET=00:14:00:00 jobs/delftblue_train.sh rm4-496-pad-plain rm4-496-pad --model.num_speakers 4'
# Submit with: dblue submit rm4-496-pad-plain.sbatch
#SBATCH --job-name=dsc-rm4-496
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

AUDIO_DIR=$PWD/data/curation/wav-sidon-pad RECIPE=plain CKPT=$PWD/checkpoints/rm4-v2/last.ckpt WORKERS=8 VAL_EVERY=20 BUDGET=00:14:00:00 jobs/delftblue_train.sh rm4-496-pad-plain rm4-496-pad --model.num_speakers 4

echo "end $(date -Is)"
