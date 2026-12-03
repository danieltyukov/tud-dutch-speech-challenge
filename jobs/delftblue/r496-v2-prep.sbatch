#!/bin/bash
# dsc-r496-prep: written by dblue on 2026-11-27 14:20 as
#   dblue new r496-v2-prep.sbatch --name dsc-r496-prep --cpus 8 --time 00:20:00 --venv piper --dir dsc -- 'set -e; [ -f data/piper/r496-v2/metadata.csv ] || python scripts/pack_trainset.py unpack /scratch/$USER/dsc-data/r496-v2.tar --audio wav-sidon --workers 8; python scripts/pad_clips.py r496-v2 --src wav-sidon --dst wav-sidon-pad --seconds 0.3 --workers 8; python scripts/pad_clips.py r496-3h-v2 --src wav-sidon --dst wav-sidon-pad --seconds 0.3 --workers 8; ls data/piper/r496-v2-pad data/piper/r496-3h-v2-pad'
# Submit with: dblue submit r496-v2-prep.sbatch
#SBATCH --job-name=dsc-r496-prep
#SBATCH --account=Education-EEMCS-MSc-EE
#SBATCH --partition=compute-p1
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3900M
#SBATCH --output=/scratch/%u/logs/%x-%j.out

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR="/scratch/$USER/.uv-cache" UV_LINK_MODE=copy PYTHONUNBUFFERED=1
source "$HOME/venvs/piper/bin/activate"
cd "/scratch/$USER/dsc"
echo "node $(hostname -s)  job $SLURM_JOB_ID  cores $SLURM_CPUS_PER_TASK  gpus ${CUDA_VISIBLE_DEVICES:-none}  start $(date -Is)"

set -e; [ -f data/piper/r496-v2/metadata.csv ] || python scripts/pack_trainset.py unpack /scratch/$USER/dsc-data/r496-v2.tar --audio wav-sidon --workers 8; python scripts/pad_clips.py r496-v2 --src wav-sidon --dst wav-sidon-pad --seconds 0.3 --workers 8; python scripts/pad_clips.py r496-3h-v2 --src wav-sidon --dst wav-sidon-pad --seconds 0.3 --workers 8; ls data/piper/r496-v2-pad data/piper/r496-3h-v2-pad

echo "end $(date -Is)"
