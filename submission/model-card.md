---
language: nl
license: cc-by-4.0
library_name: piper
pipeline_tag: text-to-speech
tags:
  - piper
  - vits
  - onnx
  - dutch
  - text-to-speech
---

# Dutch Piper voice of CML-TTS speaker 496

A Dutch text-to-speech voice for [Piper](https://github.com/OHF-Voice/piper1-gpl), made
for the Dutch Speech Challenge 2027. It speaks with the voice of speaker 496 of the Dutch
part of CML-TTS, a female LibriVox reader, and runs on a CPU with stock Piper.

Samples: https://danieltyukov.github.io/tud-dutch-speech-challenge/

## Files

| File | Content |
|---|---|
| `nl_NL-cml496-medium.onnx` | The voice for CPU inference (ONNX, 64 MB) |
| `nl_NL-cml496-medium.onnx.json` | Its configuration, including the inference settings the voice was tuned with |
| `nl_NL-cml496-medium.ckpt` | The final training checkpoint |
| `INFERENCE.md`, `requirements-inference.txt` | Installation and CPU inference, with pinned versions |
| `synthesize.py` | Turns a text file with one text per line into one WAV per line, a manifest and a ZIP |
| `dev-audio.zip` | 40 modern Dutch sentences synthesised from the files above, with the manifest of texts and settings |
| `report.pdf` | One-page system report |
| `SHA256SUMS` | Checksums of all files |

## Use

```sh
python3.12 -m venv piper-env
piper-env/bin/pip install piper-tts==1.8.0
echo "Om kwart over drie vertrekt de trein naar Groningen." | \
  piper-env/bin/python -m piper -m nl_NL-cml496-medium.onnx -f out.wav
```

The output is a 22,050 Hz mono 16-bit WAV. No option is needed: the noise scale the
voice was tuned with (0.4, where Piper's default is 0.667) is stored in the `.onnx.json`,
and Piper reads it from there. The speaking rate is Piper's default. `INFERENCE.md`
shows how to synthesise a text file with one text per line.

## Training data

The voice was trained on recordings of speaker 496 from the train split of CML-TTS Dutch
and on nothing else. She has 3,589 utterances there, about 9.4 hours, most of them from
Hildebrand's "Camera Obscura" (1839). The data was prepared in five steps.

1. **Restoration.** Her recordings are noisy: the median noise floor lies 27 dB below the
   speech. Every clip was restored with [Sidon](https://github.com/sarulab-speech/Sidon) v0.1, a
   public pretrained speech restoration model. After it the floor lies 47 dB below the
   speech.
2. **Text repair.** In many clips the corpus text starts or ends a few words away from
   where the audio was cut. By the similarity score in the corpus metadata only 4.4 of
   her 9.4 hours have a text that fits (0.9 or more). The book text was aligned with a
   Whisper transcript of the clip, heard words that the text lacked were added, words
   that were not read were removed, and the spelling of the book was kept. A second
   recogniser without a language model had to agree with the result, also on the first
   and last sounds of the clip. This leaves 6.8 hours with a text that says what the clip
   says.
3. **Spelling.** The books use the spelling from before 1947. A small rule set changes
   only spellings that would make the phonemiser say something the reader does not say,
   such as "menschen" to "mensen" and "zoû" to "zou".
4. **Selection.** Clips with a predicted naturalness (UTMOS) below 2.8 were dropped, 100
   clips were set aside as a test set, and the best 3.0 hours (1,151 clips) were
   kept.
5. **Padding.** Half of her clips begin within 30 ms of the first sound. Voices trained
   on such clips swallowed the first word of a sentence, so 0.3 s of silence was added to
   both ends of every training clip.

The restored clips and their texts are published as a dataset: https://huggingface.co/datasets/danieltyukov/cml-tts-nl-496-restored.

## Training

Piper's medium model and its documented fine-tuning recipe, both unchanged. Training
resumed from the public Dutch checkpoint `nl_NL-pim-medium`
(`epoch=5120-step=100504.ckpt`, revision `37d1bea250` of `rhasspy/piper-checkpoints`)
with batch size 32 and ran for 4,433 epochs (160,000 steps, 22.6 hours) on one NVIDIA
A100. The model architecture and the inference code are stock Piper.

## Scores

Automatic measures on 100 sentences of her reading that were kept out of training, and
on 200 sentences from books by other readers in the CML-TTS test split. The word error
rate is from Whisper large-v3-turbo and the phoneme error from a Dutch wav2vec 2.0
recogniser without a language model; lower is better. UTMOS and NISQA predict
naturalness and audio quality on a scale of 1 to 5.

"Unmodified recipe" is the same fine-tune from the same checkpoint for the same time on
her original clips (the 4.2 hours whose corpus similarity is 0.9 or more) with the corpus
texts.

| | Word error rate | Phoneme error | UTMOS | NISQA |
|---|---|---|---|---|
| **Her sentences** | | | | |
| Her recordings, restored | 0.066 | 0.067 | 3.28 | 4.62 |
| Unmodified recipe on her original clips | 0.106 | 0.090 | 3.10 | 3.61 |
| This voice, Piper's default settings | 0.096 | 0.062 | 3.54 | 4.20 |
| This voice as released | 0.092 | 0.059 | 3.59 | 4.19 |
| **Other books** | | | | |
| Unmodified recipe on her original clips | 0.105 | 0.082 | 3.04 | 3.62 |
| This voice, Piper's default settings | 0.101 | 0.056 | 3.44 | 4.30 |
| This voice as released | 0.093 | 0.052 | 3.53 | 4.28 |

The released voice differs from the row above it only in the noise scale stored in its
configuration (0.4 where Piper's default is 0.667).

## Limitations

- The voice comes from one reader of nineteenth-century prose, who reads slowly and with
  many pauses. The voice takes about 13 percent less time over a sentence than she does,
  makes about one pause fewer and moves its pitch about 60 percent as far.
- It was trained on 3 hours of speech. Foreign names and words that are rare in Dutch
  books of that period can be mispronounced. The phonemes come from espeak-ng, so its
  errors carry over.
- The training audio was restored by a neural model. Traces of that processing may be
  audible.

## Licence and credits

The voice is released under CC BY 4.0.

- Training data: CML-TTS (Oliveira et al., "CML-TTS: A Multilingual Dataset for Speech
  Synthesis in Low-Resource Languages", TSD 2023), CC BY 4.0. Its Dutch recordings come
  from Multilingual LibriSpeech and LibriVox.
- Start checkpoint: `nl_NL-pim-medium` from the Piper project.
- Restoration: Sidon (Nakata, Saito, Ueda and Saruwatari, arXiv:2509.17052), MIT licence.
- Code for data preparation, training, export and inference: https://github.com/danieltyukov/tud-dutch-speech-challenge,
  GPL-3.0-or-later.
- Trained on the DelftBlue supercomputer: Delft High Performance Computing Centre (DHPC),
  "DelftBlue Supercomputer (Phase 2)", 2024,
  https://www.tudelft.nl/dhpc/ark:/44463/DelftBluePhase2.
