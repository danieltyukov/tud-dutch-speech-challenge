#!/usr/bin/env bash
# Export checkpoints of training runs to ONNX voices and score every voice in voices/.
#
#   jobs/eval_run.sh RUN [RUN ...]
#
# For each run: the best-by-val_mos checkpoint (over every start of the run) and the newest
# checkpoint become voices/nl_NL-RUN-<tag>-medium.onnx (+ .onnx.json). The newest one gets
# the tag "last": it is last.ckpt for a run trained with patches/piper-resume.patch, and
# for an older run whichever checkpoint was written last (Lightning 2.6 leaves last.ckpt
# behind when a validation does not reach the top five by val_mel). Then the whole table is
# regenerated:
# Whisper WER on clean CML-TTS test sentences with the human recordings as the ceiling
# (reports/wer/summary.json), UTMOS on the 40 test sentences (reports/mos.json) and CPU
# real-time factor (reports/rtf.json). The WER step needs the test shards:
#   python scripts/download_shards.py --split test
# Run it when no training is using the machine: Whisper on 16 CPU threads halved the speed
# of a training run on quechua1.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export TORCH_HOME=${TORCH_HOME:-$ROOT/cache/torch-hub}
export HF_HOME=${HF_HOME:-$ROOT/cache/hf}
THREADS=${THREADS:-16}
mkdir -p voices

for RUN in "$@"; do
  ALL=runs/$RUN/lightning_logs/version_*/checkpoints
  NEWEST=$(ls -t $ALL/*.ckpt 2>/dev/null | head -1 || true)
  if [ -z "$NEWEST" ]; then echo "no checkpoints for $RUN, skipping"; continue; fi
  BEST=$(ls $ALL/epoch=*-val_mos=*.ckpt 2>/dev/null | awk -F'val_mos=' '{print $2 " " $0}' | sort -g | tail -1 | cut -d' ' -f2- || true)
  for KIND in last best; do
    if [ "$KIND" = last ]; then
      C=$NEWEST; TAG=last
      echo "$RUN: newest checkpoint $C, written $(date -r "$C" '+%d %b %H:%M'), exported as last"
    else
      C=$BEST
      [ -f "$C" ] || continue
      TAG=$(basename "$C" .ckpt | tr '=' '_' | tr -c 'A-Za-z0-9_.\n' '_')
    fi
    NAME="nl_NL-${RUN}-${TAG}-medium"
    python scripts/export_onnx.py --checkpoint "$C" --output-file "voices/$NAME.onnx"
    cp "runs/$RUN/config.json" "voices/$NAME.onnx.json"
    echo "exported $NAME from $C"
  done
done

# EXPORT_ONLY=1: stop here. Used on DelftBlue, where the runs are exported and the small
# ONNX files are then scored on quechua1 next to every other voice.
if [ "${EXPORT_ONLY:-0}" = 1 ]; then exit 0; fi

if ls data/cml-tts-nl/dutch/test-*.parquet >/dev/null 2>&1; then
  python scripts/eval_wer.py --n 40 --reference --threads "$THREADS"
else
  echo "no test shards under data/cml-tts-nl, skipping WER (see the header of this script)"
fi
python scripts/eval_mos.py --reference --threads "$THREADS"
python scripts/bench_rtf.py --threads 1 --threads 4
