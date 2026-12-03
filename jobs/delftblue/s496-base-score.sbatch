#!/bin/bash
# dsc-base496: written by dblue on 2026-11-30 09:49 as
#   dblue new s496-base-score.sbatch --name dsc-base496 --cpus 32 --time 08:00:00 --venv piper --dir dsc -- 'set -e; export TORCH_HOME=$PWD/cache/torch-hub HF_HOME=$PWD/cache/hf HF_HUB_OFFLINE=1 NUMPY_MADVISE_HUGEPAGE=0; EXPORT_ONLY=1 bash jobs/eval_run.sh s496-base-plain; python scripts/dump_curves.py runs/s496-base-plain; V=""; Q=""; for f in voices/nl_NL-s496-base-plain-*-medium.onnx; do V="$V --voice $(basename $f .onnx)"; Q="$Q reports/wer496f/$(basename $f .onnx)"; done; python scripts/eval_wer.py --from data/eval/spk496-test --n 100 --out wer496f --threads 32 $V; python scripts/eval_mos.py --cml --wer-dir wer496f --out mos496f-base.json --threads 32 $V; python scripts/eval_quality.py $Q --out quality496f-base.json --threads 32; python scripts/eval_listening.py $Q --baseline reports/wer496f/reference --out listening496f-base.json --threads 32 --workers 32; N=nl_NL-s496-base-plain-last-medium; T=base; python scripts/eval_wer.py --n 200 --out wer200 --threads 32 --voice $N; python scripts/eval_mos.py --cml --wer-dir wer200 --out mos200-$T.json --threads 32 --voice $N; python scripts/eval_quality.py reports/wer200/$N --out quality200-$T.json --threads 32; python scripts/eval_listening.py reports/wer200/$N --baseline reports/wer200/reference --out listening200-$T.json --threads 32 --workers 32'
# Submit with: dblue submit s496-base-score.sbatch
#SBATCH --job-name=dsc-base496
#SBATCH --account=Education-EEMCS-MSc-EE
#SBATCH --partition=compute-p1
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=3900M
#SBATCH --output=/scratch/%u/logs/%x-%j.out

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR="/scratch/$USER/.uv-cache" UV_LINK_MODE=copy PYTHONUNBUFFERED=1
source "$HOME/venvs/piper/bin/activate"
cd "/scratch/$USER/dsc"
echo "node $(hostname -s)  job $SLURM_JOB_ID  cores $SLURM_CPUS_PER_TASK  gpus ${CUDA_VISIBLE_DEVICES:-none}  start $(date -Is)"

set -e; export TORCH_HOME=$PWD/cache/torch-hub HF_HOME=$PWD/cache/hf HF_HUB_OFFLINE=1 NUMPY_MADVISE_HUGEPAGE=0; EXPORT_ONLY=1 bash jobs/eval_run.sh s496-base-plain; python scripts/dump_curves.py runs/s496-base-plain; V=""; Q=""; for f in voices/nl_NL-s496-base-plain-*-medium.onnx; do V="$V --voice $(basename $f .onnx)"; Q="$Q reports/wer496f/$(basename $f .onnx)"; done; python scripts/eval_wer.py --from data/eval/spk496-test --n 100 --out wer496f --threads 32 $V; python scripts/eval_mos.py --cml --wer-dir wer496f --out mos496f-base.json --threads 32 $V; python scripts/eval_quality.py $Q --out quality496f-base.json --threads 32; python scripts/eval_listening.py $Q --baseline reports/wer496f/reference --out listening496f-base.json --threads 32 --workers 32; N=nl_NL-s496-base-plain-last-medium; T=base; python scripts/eval_wer.py --n 200 --out wer200 --threads 32 --voice $N; python scripts/eval_mos.py --cml --wer-dir wer200 --out mos200-$T.json --threads 32 --voice $N; python scripts/eval_quality.py reports/wer200/$N --out quality200-$T.json --threads 32; python scripts/eval_listening.py reports/wer200/$N --baseline reports/wer200/reference --out listening200-$T.json --threads 32 --workers 32

echo "end $(date -Is)"
