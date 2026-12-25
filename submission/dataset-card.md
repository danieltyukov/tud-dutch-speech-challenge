---
language: nl
license: cc-by-4.0
task_categories:
  - text-to-speech
tags:
  - dutch
  - piper
  - cml-tts
  - librivox
pretty_name: CML-TTS Dutch speaker 496, restored clips with corrected texts
---

# CML-TTS Dutch speaker 496: restored clips with corrected texts

The training data of the voice https://huggingface.co/danieltyukov/piper-nl-cml496, an entry for the Dutch Speech Challenge
2027. It holds recordings of one reader, speaker 496 of the Dutch part of CML-TTS, after
speech restoration, with texts that were corrected to say what each clip says. Nothing
here comes from outside CML-TTS: it is a cleaned selection of the core dataset, published
so that the voice can be reproduced. Clips before and after can be heard at
https://danieltyukov.github.io/tud-dutch-speech-challenge/.

## Content

| File | Content |
|---|---|
| `audio/*.flac` | 1,151 restored clips, 3.00 hours, 22,050 Hz mono, 1.5 to 20 seconds each |
| `metadata.csv` | `file_name,text`: the text every clip was trained on |
| `clips.csv.gz` | One row for each of her 3,454 clips of 1.5 to 20 seconds: position in the CML-TTS shards, original text, corrected text and how it was built, audio measurements before and after restoration, quality scores, and whether the clip was used |

Uncompressed, the clips are 476 MB of 16-bit audio. One speaker. No synthetic speech.

## How it was made

1. **Source.** The 3,589 utterances of speaker 496 in the train split of CML-TTS Dutch,
   about 9.4 hours. She is a female LibriVox reader; most of the material is Hildebrand's
   "Camera Obscura" (1839), the rest fairy tales.
2. **Restoration.** The recordings have a noise floor 27 dB below the speech (median). Every clip
   was processed with [Sidon](https://github.com/sarulab-speech/Sidon) v0.1, a public
   pretrained speech restoration model, and resampled to 22,050 Hz at its original length
   and speech level. The floor then lies 47 dB below the speech.
3. **Corrected texts.** The corpus text of a clip is a stretch of the book that an aligner
   matched to the audio, and for this reader it often starts or ends a few words away
   from the audio. The book text was aligned word by word with a Whisper large-v3-turbo
   transcript of the restored clip. Words that were heard before or after the stretch
   were added, words of the text that were not read were removed, and the spelling and
   punctuation of the book were kept. A wav2vec 2.0 recogniser without a language model
   had to agree with the result (phoneme error at most 0.20, and the first and last
   sounds of the clip). Clips that failed were dropped. Of the 9.4 hours, 6.8 have a text
   that passes; the similarity score in the corpus metadata accepts 4.4 at 0.9 or more.
4. **Spelling.** A small rule set changes old spellings that a phonemiser would read
   differently from what the reader says ("menschen" to "mensen", "zoû" to "zou").
   Spellings that sound the same ("zoo", "groote") are left as they are.
5. **Selection.** Clips with a predicted naturalness (UTMOS) below 2.8 were dropped, 100
   clips were set aside as a test set and are not in `audio/`, and the best 3.0 hours
   were kept.

For training, 0.3 seconds of silence were added to both ends of every clip. The files
here are without that padding.

The column `text_source` in `clips.csv.gz` says how the text of a clip was obtained:
`book` (the corpus text fits), `book+heard` (heard words added), `book-trimmed` (unread
words removed), `whisper` (the recogniser transcript, used for ten clips whose book text
did not fit at all) or `dropped`.

## Limitations

- The audio was restored by a neural model. It is not the original recording, and traces
  of the processing can be audible.
- The texts were checked by two speech recognisers, not by a person. Some errors remain.
- 503 of the 3,454 original clips are quieter recordings with a constant offset in the
  waveform. The columns `speech_db`, `noise_db` and `snr_db` in `clips.csv.gz` include
  that offset, so for these clips (`snr_db` below 3) they do not describe the noise. The
  restored clips have no offset, and the columns were not used to select clips.
- The language is nineteenth-century Dutch, with words and forms that are no longer in
  use.

## Licence and credits

Released under CC BY 4.0, the licence of the source.

- CML-TTS: Oliveira et al., "CML-TTS: A Multilingual Dataset for Speech Synthesis in
  Low-Resource Languages", TSD 2023. Its Dutch recordings come from Multilingual
  LibriSpeech and LibriVox, whose volunteers read public-domain books.
- Sidon: Nakata, Saito, Ueda and Saruwatari, arXiv:2509.17052, MIT licence.
- Code that produced this dataset: https://github.com/danieltyukov/tud-dutch-speech-challenge.
