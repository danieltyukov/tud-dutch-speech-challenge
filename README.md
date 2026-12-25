<p align="center">
  <img src="assets/logo.svg" alt="Piper-496-Restored" width="340">
</p>

<p align="center">An open Dutch text-to-speech voice for Piper that runs offline on a CPU,<br>trained on 3 hours of restored recordings with corrected texts.</p>

<p align="center">
  <a href="https://github.com/danieltyukov/tud-dutch-speech-challenge/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/danieltyukov/tud-dutch-speech-challenge/ci.yml?branch=main&label=CI" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-GPL--3.0-blue" alt="Code under GPL-3.0"></a>
  <a href="https://creativecommons.org/licenses/by/4.0/"><img src="https://img.shields.io/badge/voice%20and%20data-CC%20BY%204.0-blue" alt="Voice and data under CC BY 4.0"></a>
</p>

<p align="center">
  <a href="https://danieltyukov.github.io/tud-dutch-speech-challenge/">Listen</a> ·
  <a href="https://huggingface.co/danieltyukov/piper-nl-cml496">Voice</a> ·
  <a href="https://huggingface.co/datasets/danieltyukov/cml-tts-nl-496-restored">Training data</a> ·
  <a href="submission/report/report.pdf">Report</a> ·
  <a href="docs/reproduce.md">Reproduce</a>
</p>

Entry for the [Dutch Speech Challenge 2027](https://sites.google.com/view/dutchspeechtechday/dutch-speech-challenge/dutch-speech-challenge-2027)
of Stichting Open Spraaktechnologie, which asks for a [Piper](https://github.com/OHF-Voice/piper1-gpl)
voice of speaker 496 of CML-TTS Dutch, a female LibriVox reader. Her recordings are noisy
and her texts often do not match the audio. The model and the training recipe are stock
Piper; the work went into repairing the data.

## Use the voice

```sh
pip install piper-tts==1.8.0
hf=https://huggingface.co/danieltyukov/piper-nl-cml496/resolve/main
curl -LO $hf/nl_NL-cml496-medium.onnx
curl -LO $hf/nl_NL-cml496-medium.onnx.json
echo "Om kwart over drie vertrekt de trein naar Groningen." \
  | python -m piper -m nl_NL-cml496-medium.onnx -f out.wav
```

One CPU thread is about twelve times faster than real time. [INFERENCE.md](INFERENCE.md)
has pinned versions and a script that turns a text file into one WAV per line.

## How it was made

1. **Restore the audio.** Every clip went through [Sidon](https://github.com/sarulab-speech/Sidon),
   a public restoration model. The median noise floor drops from 27 to 47 dB below the speech.
2. **Correct the texts.** The book text was aligned with a Whisper transcript, heard words
   were added and unread words removed, and a second recogniser had to agree. 6.8 of her
   9.4 hours then have a matching text; the similarity score of the corpus accepts 4.4.
3. **Keep the best 3 hours.** 1,151 clips ranked by predicted naturalness, with 0.3 s of
   silence at both ends, because voices trained without it swallowed the first word.
4. **Train.** Piper's documented fine-tune from the public `nl_NL-pim` medium checkpoint,
   22.6 hours on one NVIDIA A100.

## Results

The baseline is the same recipe for the same time on her original clips and corpus texts.

| 200 sentences from other books | Baseline | This voice |
|---|---|---|
| Phoneme error rate (wav2vec 2.0) | 0.082 | **0.052** |
| Word error rate (Whisper large-v3-turbo) | 0.105 | **0.093** |
| Predicted naturalness (UTMOS, 1 to 5) | 3.04 | **3.53** |
| Predicted audio quality (NISQA, 1 to 5) | 3.62 | **4.28** |

These are automatic measures, not a listening test. The [report](submission/report/report.pdf)
adds her own held-out sentences and what did not help: more hours, a four-reader model, a
larger decoder and extra training losses. The scores behind every number are in `reports/`.

## Limitations

- Trained on 3 hours of nineteenth-century prose: foreign names and rare words can be
  mispronounced, and the errors of espeak-ng carry over.
- It takes about 13 percent less time over a sentence than the reader does and moves its
  pitch about 60 percent as far.
- The training texts were checked by speech recognisers, not by a person, and the training
  audio was restored by a neural model.

## Licence and credits

Code: GPL-3.0-or-later. Voice and training clips: CC BY 4.0, the licence of their source.

- [CML-TTS](https://huggingface.co/datasets/ylacombe/cml-tts) (Oliveira et al., TSD 2023), from
  Multilingual LibriSpeech and the volunteers of [LibriVox](https://librivox.org).
- [Piper](https://github.com/OHF-Voice/piper1-gpl) and its `nl_NL-pim` checkpoint, and
  [Sidon](https://github.com/sarulab-speech/Sidon) (Nakata et al., arXiv:2509.17052).
- Computed on [DelftBlue](https://www.tudelft.nl/dhpc/ark:/44463/DelftBluePhase2), Delft High
  Performance Computing Centre.

Made by [Daniel Tyukov](https://danieltyukov.com/), MSc student Electrical Engineering, TU Delft.
