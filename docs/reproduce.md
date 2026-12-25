# Reproduce the voice

Every step from the public corpus to the released files. Each script starts with a
description of what it does and how it is called.

## Setup

```sh
git clone --recurse-submodules https://github.com/danieltyukov/tud-dutch-speech-challenge.git
cd tud-dutch-speech-challenge
git -C third_party/piper1-gpl apply ../../patches/piper-mel-gvar.patch
git -C third_party/piper1-gpl apply ../../patches/piper-decoder-swap.patch
git -C third_party/piper1-gpl apply ../../patches/piper-resume.patch
```

The three patches are the only changes to Piper's code and are applied in this order. The
first two add options that are off by default and were not used for this voice (see `submission/report/report.pdf`). The third is for resumed runs with PyTorch Lightning 2.6: the command line
alone defines the model on a resume, and `last.ckpt` is rewritten after every validation.
It does not change the model or the result of an uninterrupted run.

The GPU environment for the data steps and the training (CPython 3.12, PyTorch 2.14.0 with
the CUDA 12.6 wheels):

```sh
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-train.lock.txt --extra-index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements-restore.txt          # only for the restoration step
uv pip install --no-deps -e third_party/piper1-gpl
(cd third_party/piper1-gpl && python setup.py build_ext --inplace && bash build_monotonic_align.sh)
```

After the training, `filelock` in the lock file was raised from 4.2.4 to 4.3.0 and
`transformers` in `requirements-restore.txt` from 5.24.0 to 5.25.0.

The starting checkpoint, pinned to the repository revision of 17 Sep 2026 (sha256
`f0b29f94a8d73257c41b6186da23155fd3406710573a9b46f195ca77fcbc313c`):

```sh
mkdir -p checkpoints/nl_NL-pim-medium
curl -L -o "checkpoints/nl_NL-pim-medium/epoch=5120-step=100504.ckpt" \
  "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/37d1bea250e21ca0d617818d2bef1db724edb80c/nl/nl_NL/pim/medium/epoch%3D5120-step%3D100504.ckpt"
```

## Training data

These are the commands that built the set, from the corpus on Hugging Face to the padded
training clips. The restoration, the scoring and the transcription need a GPU. The result
of these steps is published as [a dataset](https://huggingface.co/datasets/danieltyukov/cml-tts-nl-496-restored), with one row per clip in
`clips.csv.gz` that says what was decided for it.

```sh
C=data/curation-496
python scripts/fetch_metadata.py                     # texts and speakers of all shards, no audio
python scripts/select_candidates.py --speakers 496 --min-lev 0 --min-dur 1.5 --max-dur 22 \
    --min-words 3 --rate-quantiles 0 1 --out $C/candidates.parquet
python scripts/extract_audio.py --candidates $C/candidates.parquet --out $C --workers 24
python scripts/score_utmos.py --curation $C --batch 16
python scripts/restore_audio.py --curation $C        # Sidon, writes $C/wav-sidon
python scripts/score_utmos.py --curation $C --wav wav-sidon --metrics metrics_sidon.parquet \
    --out utmos_sidon.parquet --batch 16
python scripts/transcribe_clips.py --curation $C --version sidon
python scripts/repair_text.py --curation $C --version sidon
python scripts/merge_curation.py $C                  # her tables and clips into data/curation
python scripts/holdout_set.py --speaker 496 --n 100 --name spk496-test
python scripts/build_trainset.py --name r496-3h-v2 --speakers 496 --hours 3 --version sidon \
    --repair --min-lev 0 --max-per 0.05 --edge-words --min-utmos 2.8 --snr-floor-quantile 0 \
    --balance-duration --exclude data/eval/spk496-test/ids.txt
python scripts/pad_clips.py r496-3h-v2 --src wav-sidon --dst wav-sidon-pad --seconds 0.3 --workers 8
```

## Training and export

```sh
AUDIO_DIR=$PWD/data/curation/wav-sidon-pad RECIPE=plain WORKERS=8 BUDGET=00:22:30:00 \
    jobs/train.sh r496-3h-v2-pad-plain r496-3h-v2-pad \
    --trainer.check_val_every_n_epoch 30 --trainer.log_every_n_steps 50
jobs/eval_run.sh r496-3h-v2-pad-plain                # checkpoints to ONNX voices in voices/
```

`RECIPE=plain` is Piper's `python -m piper.train fit --ckpt_path CHECKPOINT` with the
settings above; `DRY=1` prints the command without running it. `BUDGET` is the training
time, 22.5 hours here. The released voice is the last checkpoint of that run.
`jobs/delftblue/r496-3h-v2-pad-plain.sbatch` is the Slurm job that trained it, through
`jobs/delftblue_train.sh`, which runs the command above from a copy of the data on the
node's local disk.

## Scores

```sh
python scripts/download_shards.py --split test       # the 200 sentences from other books
V="--voice nl_NL-r496-3h-v2-pad-plain-last-medium"
python scripts/eval_wer.py --from data/eval/spk496-test --out wer496 --reference --threads 32 $V
python scripts/eval_mos.py --reference --cml --wer-dir wer496 --out mos496.json --threads 32 $V
python scripts/eval_quality.py reports/wer496/reference reports/wer496/nl_NL-* --out quality496.json --threads 32
python scripts/eval_listening.py reports/wer496/reference reports/wer496/nl_NL-* \
    --baseline reports/wer496/reference --out listening496.json --threads 32 --workers 32
```

`jobs/delftblue/r496-final-score.sbatch` and `jobs/delftblue/r496-release-and-score.sbatch`
hold the full scoring of the final candidates and of the released file. The numbers of the
tables in the README and the report are in `reports/` (`wer496f`, `mos496f*.json`, `quality496f*.json`,
`listening496f*.json`).

## Release folders

`scripts/build_release.py` assembles what is on Hugging Face: `model` copies the voice with
the chosen settings, the checkpoint and the documents, `dataset` writes the training clips
as FLAC with their texts and the table of all her clips.

## Website

`scripts/build_site.py` writes the audio and the level bars of `site/` from the release
folders and the public corpus. The page is plain HTML, CSS and JavaScript and is deployed
by `.github/workflows/pages.yml`.

## Repository layout

| Path | What |
|---|---|
| `scripts/fetch_metadata.py`, `select_candidates.py`, `extract_audio.py` | From the corpus to candidate clips at 22,050 Hz with audio measurements |
| `scripts/restore_audio.py`, `compare_restored.py` | Restoration with Sidon, and original against restored clips |
| `scripts/score_utmos.py`, `transcribe_clips.py` | Predicted naturalness and Whisper transcripts of the clips |
| `scripts/repair_text.py`, `textnorm_nl.py`, `mine_spelling.py`, `check_phonemes.py` | Corrected texts and the spelling rules |
| `scripts/holdout_set.py`, `build_trainset.py`, `pad_clips.py`, `merge_curation.py` | Test set, training set, padding |
| `jobs/train.sh`, `jobs/eval_run.sh`, `jobs/delftblue/` | Training, export to ONNX, and the Slurm jobs that were run |
| `scripts/eval_wer.py`, `eval_mos.py`, `eval_quality.py`, `eval_listening.py`, `sweep_inference.py` | Scoring of voices and of inference settings |
| `scripts/synthesize.py`, `bench_rtf.py` | One WAV per text on a CPU, and speed |
| `scripts/build_release.py`, `export_manifest.py` | The model and dataset folders for Hugging Face |
| `patches/` | The three patches to Piper's training code |
| `tests/` | Checks for the spelling rules, the text repair, the clip-boundary filter and the patches |
| `submission/` | Model card, dataset card and the one-page report |
| `reports/` | Scores, validation curves and sweeps |
| `third_party/piper1-gpl` | Piper as a git submodule |
| `site/` | The project page |
