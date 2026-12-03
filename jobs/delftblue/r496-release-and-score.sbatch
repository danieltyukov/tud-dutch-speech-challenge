#!/bin/bash
# dsc-release496: written by dblue on 2026-12-01 12:20 as
#   dblue new r496-release-and-score.sbatch --name dsc-release496 --cpus 32 --time 03:00:00 --venv piper --dir dsc -- 'set -e; export TORCH_HOME=$PWD/cache/torch-hub HF_HOME=$PWD/cache/hf HF_HUB_OFFLINE=1 NUMPY_MADVISE_HUGEPAGE=0; rm -rf release/model; python scripts/build_release.py model --voice voices/nl_NL-r496-3h-v2-pad-plain-last-medium.onnx --checkpoint runs/r496-3h-v2-pad-plain/lightning_logs/version_1489634/checkpoints/last.ckpt --noise-scale 0.4 --length-scale 1.0 --texts data/test_sentences_nl.txt; cp release/model/nl_NL-cml496-medium.onnx release/model/nl_NL-cml496-medium.onnx.json voices/; N=nl_NL-cml496-medium; python scripts/eval_wer.py --from data/eval/spk496-test --n 100 --out wer496f --threads 32 --voice $N; python scripts/eval_mos.py --cml --wer-dir wer496f --out mos496f-final.json --threads 32 --voice $N; python scripts/eval_quality.py reports/wer496f/$N --out quality496f-final.json --threads 32; python scripts/eval_listening.py reports/wer496f/$N --baseline reports/wer496f/reference --out listening496f-final.json --threads 32 --workers 32; python scripts/eval_wer.py --n 200 --out wer200 --threads 32 --voice $N; python scripts/eval_mos.py --cml --wer-dir wer200 --out mos200-final.json --threads 32 --voice $N; python scripts/eval_quality.py reports/wer200/$N --out quality200-final.json --threads 32; python scripts/eval_listening.py reports/wer200/$N --baseline reports/wer200/reference --out listening200-final.json --threads 32 --workers 32'
# Submit with: dblue submit r496-release-and-score.sbatch
#SBATCH --job-name=dsc-release496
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

set -e; export TORCH_HOME=$PWD/cache/torch-hub HF_HOME=$PWD/cache/hf HF_HUB_OFFLINE=1 NUMPY_MADVISE_HUGEPAGE=0; rm -rf release/model; python scripts/build_release.py model --voice voices/nl_NL-r496-3h-v2-pad-plain-last-medium.onnx --checkpoint runs/r496-3h-v2-pad-plain/lightning_logs/version_1489634/checkpoints/last.ckpt --noise-scale 0.4 --length-scale 1.0 --texts data/test_sentences_nl.txt; cp release/model/nl_NL-cml496-medium.onnx release/model/nl_NL-cml496-medium.onnx.json voices/; N=nl_NL-cml496-medium; python scripts/eval_wer.py --from data/eval/spk496-test --n 100 --out wer496f --threads 32 --voice $N; python scripts/eval_mos.py --cml --wer-dir wer496f --out mos496f-final.json --threads 32 --voice $N; python scripts/eval_quality.py reports/wer496f/$N --out quality496f-final.json --threads 32; python scripts/eval_listening.py reports/wer496f/$N --baseline reports/wer496f/reference --out listening496f-final.json --threads 32 --workers 32; python scripts/eval_wer.py --n 200 --out wer200 --threads 32 --voice $N; python scripts/eval_mos.py --cml --wer-dir wer200 --out mos200-final.json --threads 32 --voice $N; python scripts/eval_quality.py reports/wer200/$N --out quality200-final.json --threads 32; python scripts/eval_listening.py reports/wer200/$N --baseline reports/wer200/reference --out listening200-final.json --threads 32 --workers 32

echo "end $(date -Is)"
