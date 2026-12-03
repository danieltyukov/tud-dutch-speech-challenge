# Inference on CPU

The delivered voice is a standard Piper voice: `nl_NL-cml496-medium.onnx` and its
`nl_NL-cml496-medium.onnx.json` next to it. It runs with stock Piper on a CPU, without a
GPU or an internet connection. The voice is speaker 496 of CML-TTS Dutch.

## Install

Python 3.12 on Linux x86-64 is what was tested.

```sh
python3.12 -m venv piper-env
piper-env/bin/pip install -r requirements-inference.txt     # piper-tts 1.8.0, onnxruntime 1.32.0, numpy 2.5.5
```

## One sentence

```sh
VOICE=nl_NL-cml496-medium.onnx      # nl_NL-cml496-medium.onnx.json has to sit next to it
echo "Om kwart over drie vertrekt de trein naar Groningen." | piper-env/bin/python -m piper -m "$VOICE" -f out.wav
```

The output is a 22,050 Hz mono 16-bit WAV. The inference settings of the voice (noise
scale 0.4, length scale 1.0, duration noise 0.8) are stored in the `inference` block of
the `.onnx.json`, and Piper uses them when no flag is given, so no option is needed to
reproduce the submitted audio. The voice has one speaker, so no `--speaker` option is
needed either.

## One WAV per text

`synthesize.py` (next to the voice in the model repository, `scripts/synthesize.py` in the
code repository) reads a text file with one text per line and writes one WAV per line, a
manifest with the text, the audio length and the synthesis time of every file, and a ZIP
of all of it. A line of the form `id<TAB>text` names its file `id.wav`; other lines are
numbered `0001.wav`, `0002.wav` and so on.

```sh
piper-env/bin/python synthesize.py texts.txt --voice "$VOICE" --out audio --threads 1 --zip
```

It needs nothing beyond the three packages above. The text is passed to Piper as it is:
no rewriting, no per-sentence settings.

The same with stock Piper alone, which loads the voice once per line and is slower:

```sh
n=0
while IFS= read -r line; do
  n=$((n+1))
  echo "$line" | piper-env/bin/python -m piper -m "$VOICE" -f "$(printf '%04d' "$n").wav"
done < texts.txt
```

## Speed

Measured with the command above on one thread of an AMD EPYC 7763, in the environment of
`requirements-inference.txt`: 0.08 seconds of computing per second of audio, twelve times
faster than real time. `audio/manifest.json` records the real-time factor of every run and
the CPU it ran on.
