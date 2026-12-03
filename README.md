# Piper-496-Restored

A Dutch text-to-speech voice for [Piper](https://github.com/OHF-Voice/piper1-gpl), entered
in the Dutch Speech Challenge 2027 of Stichting Open Spraaktechnologie. The challenge asks
for a Piper voice of speaker 496 of the Dutch part of CML-TTS, a female LibriVox reader,
trained on that corpus and running on a CPU.

The model and the training recipe are stock Piper (medium, 22,050 Hz). The work went into
the training data: her recordings were restored, her texts were corrected to say what each
clip says, and the best 3 hours were kept.

| | |
|---|---|
| Voice, checkpoint, inference instructions | https://huggingface.co/danieltyukov/piper-nl-cml496 |
| Training clips, corrected texts, the decision for every clip | https://huggingface.co/datasets/danieltyukov/cml-tts-nl-496-restored |
| One-page report | `submission/report/report.pdf` |
| Inference on a CPU | `INFERENCE.md` |

Daniel Tyukov, MSc student Electrical Engineering, Delft University of Technology.

## Results

Automatic measures on 100 held-out sentences of her own reading and on 200 sentences from
other books of the CML-TTS test split. WER is the word error rate of Whisper
large-v3-turbo, PER the phoneme error rate of a wav2vec 2.0 recogniser without a language
model, UTMOS a predicted naturalness score and NISQA a predicted audio quality score. The
baseline is the same fine-tune for the same time on her original clips (the 4.2 hours with
a corpus transcript similarity of 0.9 or more) with the corpus texts.

| | Her held-out sentences | | | | Other books | | | |
|---|---|---|---|---|---|---|---|---|
| | WER | PER | UTMOS | NISQA | WER | PER | UTMOS | NISQA |
| Her recordings, restored | 0.066 | 0.067 | 3.28 | 4.62 | | | | |
| Baseline: unmodified recipe, original clips | 0.106 | 0.090 | 3.10 | 3.61 | 0.105 | 0.082 | 3.04 | 3.62 |
| This voice, Piper's default settings | 0.096 | 0.062 | 3.54 | 4.20 | 0.101 | 0.056 | 3.44 | 4.30 |
| This voice as released (noise scale 0.4) | 0.092 | 0.059 | 3.59 | 4.19 | 0.093 | 0.052 | 3.53 | 4.28 |

The data work raises predicted naturalness and audio quality by 0.4 to 0.7 points and
removes a third of the phoneme errors. WER moves little, because Whisper also understands
the noisy baseline voice. On one thread of an AMD EPYC 7763 the voice needs 0.08 seconds
of computing per second of audio.

## How the voice was made

Speaker 496 has 9.4 hours in the corpus. Her recordings are noisy home recordings, and her
corpus texts often do not match the audio.

1. **Restoration.** Her noise floor lies 25 dB below the speech; for the readers with the
   most hours in the corpus it is 48 dB. Every clip was restored with
   [Sidon](https://github.com/sarulab-speech/Sidon) v0.1, a public pretrained speech
   restoration model, which brings her floor to 48 dB (`scripts/restore_audio.py`).
2. **Text repair.** Her corpus texts often start or end a few words away from the cut in
   the audio: the similarity score of the corpus accepts 4.4 of the 9.4 hours at 0.9. The
   book text was aligned word by word with a Whisper transcript. Words that were heard but
   missing were added, words that were not read were removed, and the spelling of the book
   was kept. A wav2vec 2.0 recogniser without a language model had to agree with the
   result, also on the first and last sounds of the clip. 6.8 hours pass
   (`scripts/repair_text.py`).
3. **Spelling.** A few rules modernise forms that the phonemiser would read differently
   from the reader ("menschen" to "mensen"). A rule is kept only if a recogniser without a
   language model hears the modern form, because Whisper writes modern spelling whatever
   was said (`scripts/textnorm_nl.py`).
4. **Selection.** Clips below a predicted naturalness (UTMOS) of 2.8 were dropped, 100
   clips were held out for testing, and the best 3.0 hours (1,151 clips) were kept
   (`scripts/build_trainset.py`).
5. **Padding.** Half of her clips begin within 30 ms of the first sound. Voices trained on
   such clips dropped the first word of a sentence, so every training clip got 0.3 seconds
   of silence at both ends (`scripts/pad_clips.py`).

Training is Piper's documented fine-tune: resumed with `--ckpt_path` from the public
`nl_NL-pim` medium checkpoint, batch size 32, 4,433 epochs (160,000 steps) in 22.6 hours on
one NVIDIA A100. Inference is stock Piper 1.8.0. The voice's `.onnx.json` stores a noise
scale of 0.4 instead of Piper's 0.667, which improved predicted naturalness and word error
rate at a small cost in pitch movement. Speaking faster or slower than Piper's default
rate improved nothing.

## Use the voice

```sh
python3.12 -m venv piper-env
piper-env/bin/pip install -r requirements-inference.txt
for f in nl_NL-cml496-medium.onnx nl_NL-cml496-medium.onnx.json; do
  curl -L -O "https://huggingface.co/danieltyukov/piper-nl-cml496/resolve/main/$f"
done
echo "Om kwart over drie vertrekt de trein naar Groningen." \
  | piper-env/bin/python -m piper -m nl_NL-cml496-medium.onnx -f out.wav
```

`INFERENCE.md` has the rest: one WAV per line of a text file with `scripts/synthesize.py`,
the stored settings and the speed measurement.

## Reproduce

### Setup

```sh
git clone --recurse-submodules https://github.com/danieltyukov/tud-dutch-speech-challenge.git
cd tud-dutch-speech-challenge
git -C third_party/piper1-gpl apply ../../patches/piper-mel-gvar.patch
git -C third_party/piper1-gpl apply ../../patches/piper-decoder-swap.patch
git -C third_party/piper1-gpl apply ../../patches/piper-resume.patch
```

The three patches are the only changes to Piper's code and are applied in this order. The
first two add options that are off by default and were not used for this voice (see What
did not help). The third is for resumed runs with PyTorch Lightning 2.6: the command line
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

The starting checkpoint, pinned to the repository revision of 17 Sep 2026 (sha256
`f0b29f94a8d73257c41b6186da23155fd3406710573a9b46f195ca77fcbc313c`):

```sh
mkdir -p checkpoints/nl_NL-pim-medium
curl -L -o "checkpoints/nl_NL-pim-medium/epoch=5120-step=100504.ckpt" \
  "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/37d1bea250e21ca0d617818d2bef1db724edb80c/nl/nl_NL/pim/medium/epoch%3D5120-step%3D100504.ckpt"
```

### Training data

These are the commands that built the set, from the corpus on Hugging Face to the padded
training clips. The restoration, the scoring and the transcription need a GPU. The result
of these steps is published as the dataset linked above, with one row per clip in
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

### Training and export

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

### Scores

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
table above are in `reports/` (`wer496f`, `mos496f*.json`, `quality496f*.json`,
`listening496f*.json`).

### Release folders

`scripts/build_release.py` assembles what is on Hugging Face: `model` copies the voice with
the chosen settings, the checkpoint and the documents, `dataset` writes the training clips
as FLAC with their texts and the table of all her clips.

## What did not help

For speaker 496, each against the released voice:

- All 5.2 hours of her usable clips instead of the best 3, at the same number of steps:
  WER 0.112 against 0.096.
- One model of four readers: fewer phoneme errors on other books (0.044 against 0.056),
  but lower predicted naturalness (3.36 against 3.44).
- That four-reader model trained further on her alone: the phoneme advantage is lost.
- Starting from another restored female voice instead of the public checkpoint.

On other readers of the corpus, earlier in the project:

- Piper's larger decoder ("high" layout) under a medium voice
  (`patches/piper-decoder-swap.patch`).
- An extra multi-resolution discriminator during training.
- A loss on the variance of the mel spectrogram (`patches/piper-mel-gvar.patch`).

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

Every script starts with a description of what it does and how it is called.

## Limitations

- The voice takes about 13 percent less time over a sentence than the reader does and
  moves its pitch about 60 percent as far.
- It was trained on 3 hours of nineteenth-century prose, so foreign names and rare words
  can be mispronounced, and the errors of espeak-ng carry over.
- The training texts were checked by speech recognisers, not by a person.
- The training audio was restored by a neural model. It is not the original recording.

## Licences and credits

The code of this repository is under GPL-3.0-or-later (`LICENSE`); the training patches
derive from Piper, which is GPL-3.0. The voice and the published training clips are under
CC BY 4.0, the licence of their source.

- CML-TTS: Oliveira et al., "CML-TTS: A Multilingual Dataset for Speech Synthesis in
  Low-Resource Languages", TSD 2023. Its Dutch recordings come from Multilingual
  LibriSpeech and LibriVox, whose volunteers read public-domain books.
- Piper: https://github.com/OHF-Voice/piper1-gpl. The starting checkpoint is `nl_NL-pim`
  medium from https://huggingface.co/datasets/rhasspy/piper-checkpoints.
- Sidon: Nakata, Saito, Ueda and Saruwatari, arXiv:2509.17052, MIT licence.
- Recognisers and predictors used for checking and scoring: Whisper large-v3-turbo through
  faster-whisper, `jonatasgrosman/wav2vec2-large-xlsr-53-dutch`, UTMOS22, NISQA and DNSMOS.
- Computed on DelftBlue: Delft High Performance Computing Centre (DHPC), DelftBlue
  Supercomputer (Phase 2), 2024, https://www.tudelft.nl/dhpc/ark:/44463/DelftBluePhase2.
  About 500 GPU-hours in 40 jobs went into the project, 22.6 of them into the released
  voice.
