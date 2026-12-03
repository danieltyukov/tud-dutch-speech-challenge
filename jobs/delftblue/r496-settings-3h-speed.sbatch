#!/bin/bash
# dsc-set496-speed: written by dblue on 2026-12-01 11:41 as
#   dblue new r496-settings-3h-speed.sbatch --name dsc-set496-speed --cpus 32 --time 03:00:00 --venv piper --dir dsc -- 'set -e; export TORCH_HOME=$PWD/cache/torch-hub HF_HOME=$PWD/cache/hf HF_HUB_OFFLINE=1 NUMPY_MADVISE_HUGEPAGE=0; B=nl_NL-r496-3h-v2-pad-plain-last-medium; D=set496-3h-speed; V=""; Q=""; for o in "l=1.0,n=0.4" "l=0.92,n=0.4" "l=0.85,n=0.4"; do V="$V --voice $B@$o"; Q="$Q reports/$D/$B-$(echo $o | tr -d = | tr , -)"; done; python scripts/eval_wer.py --from data/eval/spk496-test --n 100 --out $D --reference --threads 32 $V; python scripts/eval_mos.py --reference --cml --wer-dir $D --out mos-$D.json --threads 32 $V; python scripts/eval_listening.py reports/$D/reference $Q --baseline reports/$D/reference --out listening-$D.json --threads 32 --workers 32'
# Submit with: dblue submit r496-settings-3h-speed.sbatch
#SBATCH --job-name=dsc-set496-speed
#SBATCH --account=Education-EEMCS-MSc-EE
#SBATCH --partition=compute-p1
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=3900M
#SBATCH --output=/scratch/%u/logs/%x-%j.out

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR="/scratch/$USER/.uv-cache" UV_LINK_MODE=copy PYTHONUNBUFFERED=1
source "$HOME/venvs/piper/bin/activate"
cd "/scratch/$USER/dsc"
echo "node $(hostname -s)  job $SLURM_JOB_ID  cores $SLURM_CPUS_PER_TASK  gpus ${CUDA_VISIBLE_DEVICES:-none}  start $(date -Is)"

set -e; export TORCH_HOME=$PWD/cache/torch-hub HF_HOME=$PWD/cache/hf HF_HUB_OFFLINE=1 NUMPY_MADVISE_HUGEPAGE=0; B=nl_NL-r496-3h-v2-pad-plain-last-medium; D=set496-3h-speed; V=""; Q=""; for o in "l=1.0,n=0.4" "l=0.92,n=0.4" "l=0.85,n=0.4"; do V="$V --voice $B@$o"; Q="$Q reports/$D/$B-$(echo $o | tr -d = | tr , -)"; done; python scripts/eval_wer.py --from data/eval/spk496-test --n 100 --out $D --reference --threads 32 $V; python scripts/eval_mos.py --reference --cml --wer-dir $D --out mos-$D.json --threads 32 $V; python scripts/eval_listening.py reports/$D/reference $Q --baseline reports/$D/reference --out listening-$D.json --threads 32 --workers 32

echo "end $(date -Is)"
