#!/usr/bin/env bash
# Fine-tune a Piper medium voice on a dataset built by scripts/build_trainset.py.
#
#   jobs/train.sh RUN DATASET [extra `piper.train fit` arguments]
#
# First start, RECIPE=mrd (default): copies every matching weight from the warm-start
# checkpoint (CKPT), starts fresh optimizers and adds the multi-resolution discriminator,
# which exists only during training and costs nothing at inference.
# First start, RECIPE=plain: Piper's documented fine-tune, `--ckpt_path CKPT`. It restores
# the checkpoint's optimizers and learning-rate schedule and adds nothing to the model.
# First start, RECIPE=warm: copies every matching weight like mrd, with fresh optimizers and
# without the extra discriminator. For a model whose shape differs from the checkpoint's,
# where the strict load of plain fails: several speakers (--model.num_speakers N adds the
# speaker embedding) or a larger decoder.
# With DEC_CKPT set, a first start with RECIPE=warm also takes the waveform decoder from
# that checkpoint (patches/piper-decoder-swap.patch): CKPT gives the voice, DEC_CKPT the
# decoder, for example the larger decoder of a "high" checkpoint. Pass the decoder layout
# and `--model.train_decoder_only true` as extra arguments for the first phase.
# Later starts: if runs/RUN already holds checkpoints, training resumes from the newest one.
# That is last.ckpt for a run started with patches/piper-resume.patch, which rewrites it
# after every validation. Without the patch Lightning 2.6 rewrites last.ckpt only when a
# validation reaches the top five by val_mel, and a top-five val_mos checkpoint can be
# newer. The warm-start arguments are not passed on a resume, and the patch also keeps
# Lightning from reading them back out of the checkpoint: they would overwrite the progress.
#
#
# BUDGET=DD:HH:MM:SS limits the training time of this start. Use it instead of
# --trainer.max_time: Lightning's timer keeps the time already used inside the checkpoint,
# so a resumed run given the same max_time again stops at once. BUDGET is added to the time
# the resumed checkpoint carries (scripts/time_limit.py).
#
# DECODER=high builds the model with the decoder layout of Piper's "high" voices (512
# channels, four upsampling stages) instead of the medium one. It has to be set on every
# start of such a run, resumed ones included.
#
# Environment: RECIPE (mrd|plain|warm), CKPT (warm-start checkpoint), DEC_CKPT, DECODER, BATCH (32), WORKERS (8),
# VAL_SPLIT (0.005), TEST_EXAMPLES (20, the utterances synthesised each epoch for val_mos),
# BUDGET (no limit when unset), DRY (1: print the training command and stop), AUDIO_DIR (where
# the clips of the set are, default data/curation/wav; scripts/pad_clips.py writes another),
# CACHE_DIR (the training cache of the set, default cache/DATASET).
set -euo pipefail
RUN=$1; DATASET=$2; shift 2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CKPT=${CKPT:-$ROOT/checkpoints/nl_NL-pim-medium/epoch=5120-step=100504.ckpt}
export TORCH_HOME=${TORCH_HOME:-$ROOT/cache/torch-hub}
# numpy asks the kernel for huge pages for every array of 4 MB or more. Where memory is
# fragmented (quechua1, 22 Nov 2026) each such request stalls in the kernel while it tries
# to assemble one, in the main thread of the trainer, at every step: a run went from 1.5
# to 0.9 steps per second with 45 percent of a core in kernel time. Without the request
# the arrays get ordinary pages at once.
export NUMPY_MADVISE_HUGEPAGE=${NUMPY_MADVISE_HUGEPAGE:-0}
OUT=$ROOT/runs/$RUN
RECIPE=${RECIPE:-mrd}
mkdir -p "$OUT"

LAST=$(ls -t "$OUT"/lightning_logs/version_*/checkpoints/*.ckpt 2>/dev/null | head -1 || true)
if [ -n "$LAST" ]; then
  echo "resuming $RUN from $LAST"
  START=(--ckpt_path "$LAST")
elif [ "$RECIPE" = plain ]; then
  echo "starting $RUN from $CKPT (plain recipe: strict resume of the checkpoint)"
  START=(--ckpt_path "$CKPT")
elif [ "$RECIPE" = warm ]; then
  echo "starting $RUN from $CKPT (warm start of the matching weights, fresh optimizers)"
  START=(--model.warmstart_ckpt "$CKPT")
  if [ -n "${DEC_CKPT:-}" ]; then
    echo "decoder from $DEC_CKPT"
    START+=(--model.decoder_warmstart_ckpt "$DEC_CKPT")
  fi
else
  echo "starting $RUN from $CKPT (warm start, fresh optimizers, extra discriminator)"
  START=(--model.warmstart_ckpt "$CKPT")
fi
[ "$RECIPE" = mrd ] && MRD=true || MRD=false

LAYOUT=()
if [ "${DECODER:-medium}" = high ]; then
  LAYOUT=(--model.resblock 1 --model.resblock_kernel_sizes "(3,7,11)"
          --model.resblock_dilation_sizes "((1,3,5),(1,3,5),(1,3,5))"
          --model.upsample_rates "(8,8,2,2)" --model.upsample_initial_channel 512
          --model.upsample_kernel_sizes "(16,16,4,4)")
fi

LIMIT=()
if [ -n "${BUDGET:-}" ]; then
  # the checkpoint whose training time counts against the limit: the one resumed from, or,
  # on a first start with the plain recipe, CKPT itself (one of our own runs carries its hours)
  BASE=$LAST
  if [ -z "$BASE" ] && [ "$RECIPE" = plain ]; then BASE=$CKPT; fi
  LIMIT=(--trainer.max_time "$(python "$ROOT/scripts/time_limit.py" "$BUDGET" ${BASE:+"$BASE"})")
  echo "time limit ${LIMIT[1]}: $BUDGET for this start plus what the checkpoint carries"
fi

CMD=(python -m piper.train fit \
  --data.voice_name "$RUN" \
  --data.csv_path "$ROOT/data/piper/$DATASET/metadata.csv" \
  --data.audio_dir "${AUDIO_DIR:-$ROOT/data/curation/wav}" \
  --data.espeak_voice nl \
  --data.cache_dir "${CACHE_DIR:-$ROOT/cache/$DATASET}" \
  --data.config_path "$OUT/config.json" \
  --data.batch_size "${BATCH:-32}" \
  --data.num_workers "${WORKERS:-8}" \
  --data.validation_split "${VAL_SPLIT:-0.005}" \
  --data.num_test_examples "${TEST_EXAMPLES:-20}" \
  --model.sample_rate 22050 \
  --model.use_mrd "$MRD" \
  --trainer.accelerator gpu --trainer.devices 1 \
  --trainer.default_root_dir "$OUT" \
  ${LAYOUT[@]+"${LAYOUT[@]}"} ${LIMIT[@]+"${LIMIT[@]}"} "${START[@]}" "$@")

if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
exec "${CMD[@]}"
