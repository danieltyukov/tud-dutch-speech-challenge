#!/usr/bin/env bash
# One training job on DelftBlue: jobs/delftblue_train.sh RUN DATASET [extra piper.train args]
#
# Compute nodes have no internet, so everything is staged first on a login node:
#   /scratch/$USER/dsc-data/DATASET.tar    from scripts/pack_trainset.py pack (made on quechua1)
#   /scratch/$USER/dsc-data/torch-hub.tar  the cached UTMOS predictor used for val_mos
#   checkpoints/nl_NL-pim-medium/...ckpt   the pinned warm-start checkpoint (README, Setup)
# The first job unpacks the two archives; later jobs find the data and resume from last.ckpt.
# A job may run 24 hours, so the trainer stops itself after MAX_TIME and leaves a margin
# for unpacking and the training cache (one process, roughly 20 minutes per 30 h of audio).
set -euo pipefail
RUN=$1; DATASET=$2; shift 2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE=${STAGE:-/scratch/$USER/dsc-data}
cd "$ROOT"

if [ ! -f "data/piper/$DATASET/.unpacked" ]; then
  python scripts/pack_trainset.py unpack "$STAGE/$DATASET.tar" --workers "${SLURM_CPUS_PER_TASK:-8}"
  touch "data/piper/$DATASET/.unpacked"
fi
if [ ! -d cache/torch-hub/hub ]; then
  mkdir -p cache
  tar -xf "$STAGE/torch-hub.tar" -C cache
fi

# The training cache is three small files per clip, and scratch (BeeGFS) serves small files
# slowly: 30 to 105 ms each from a compute node on 22 Nov 2026, which left the GPU idle most
# of the time. So the job trains from a cache on the node's local disk ($TMPDIR). It comes
# from cache/DATASET.tar on scratch (one large file, read fast), or from the folder
# cache/DATASET copied with many threads, or Piper builds it there from the clips. After a
# run the tar is written if it is missing, so the next job on another node starts quickly.
# LOCAL_CACHE=0 trains from scratch as before.
if [ "${LOCAL_CACHE:-1}" = 1 ] && [ -n "${TMPDIR:-}" ] && [ "${DRY:-0}" != 1 ]; then
  export CACHE_DIR=$TMPDIR/dsc-cache/$DATASET
  mkdir -p "$TMPDIR/dsc-cache"
  if [ -f "cache/$DATASET.tar" ]; then
    tar -xf "cache/$DATASET.tar" -C "$TMPDIR/dsc-cache"
    echo "training cache from cache/$DATASET.tar: $(ls "$CACHE_DIR" | wc -l) files in $CACHE_DIR"
  elif [ -d "cache/$DATASET" ]; then
    python scripts/stage_cache.py "cache/$DATASET" "$CACHE_DIR" --threads 16
  else
    echo "no training cache on scratch yet, Piper builds it in $CACHE_DIR"
  fi
fi

[ "${DRY:-0}" = 1 ] || nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# The 22.5 hours are this job's training time: jobs/train.sh adds the time a resumed run
# has already used, so submitting the same batch file again gives another 22.5 hours.
export BUDGET=${BUDGET:-${MAX_TIME:-00:22:30:00}}
rc=0
jobs/train.sh "$RUN" "$DATASET" \
  --trainer.check_val_every_n_epoch "${VAL_EVERY:-2}" \
  --trainer.log_every_n_steps 50 "$@" || rc=$?

if [ -n "${CACHE_DIR:-}" ] && [ -d "$CACHE_DIR" ] && [ ! -f "cache/$DATASET.tar" ]; then
  mkdir -p cache
  tar -cf "cache/$DATASET.tar.part" -C "$TMPDIR/dsc-cache" "$DATASET" && mv "cache/$DATASET.tar.part" "cache/$DATASET.tar"
  echo "training cache saved as cache/$DATASET.tar"
fi
exit $rc
