"""One WAV per input text with a Piper voice on CPU, for the submission.

The regulations ask for one WAV per organiser text. The input is a text file with one
text per line; a line of the form `id<TAB>text` names its file `id.wav`, other lines are
numbered 0001.wav, 0002.wav and so on. A manifest records the text, the audio length and
the synthesis time of every file, so the real-time factor of the run is on record.

    python scripts/synthesize.py data/test_sentences_nl.txt \
        --voice voices/nl_NL-pim-medium.onnx --out reports/synth/pim --threads 1 --zip

--modernise applies the training-time spelling rules (scripts/textnorm_nl.py). It is off
by default: the voices are trained on modernised text and evaluation texts are modern Dutch.
"""
import argparse
import json
import pathlib
import platform
import time
import wave
import zipfile

import onnxruntime as ort
from piper import PiperVoice, SynthesisConfig


def load_voice(path, threads):
    """A Piper voice on CPU with a fixed number of threads (0: onnxruntime's default).

    Kept here, with no import from the rest of this repository, so that the script runs in
    an environment that has piper-tts and nothing else (requirements-inference.txt).
    """
    voice = PiperVoice.load(path)
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    object.__setattr__(voice, "session", session)
    return voice


def read_texts(path):
    items = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        if "\t" in line:
            name, text = line.split("\t", 1)
            items.append((name.strip(), text.strip()))
        else:
            items.append((f"{len(items) + 1:04d}", line.strip()))
    names = [n for n, _ in items]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate ids in the input file")
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("texts")
    ap.add_argument("--voice", required=True, help="path to the .onnx file; its .onnx.json sits next to it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--length-scale", type=float)
    ap.add_argument("--noise-scale", type=float)
    ap.add_argument("--noise-w-scale", type=float)
    ap.add_argument("--modernise", action="store_true")
    ap.add_argument("--zip", action="store_true", help="also write OUT.zip with the WAV files and the manifest")
    a = ap.parse_args()

    modernise = None
    if a.modernise:  # imported only here, so that the script runs alone next to a released voice
        from textnorm_nl import modernise
    items = read_texts(a.texts)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    voice = load_voice(a.voice, a.threads)
    cfg = SynthesisConfig(length_scale=a.length_scale, noise_scale=a.noise_scale, noise_w_scale=a.noise_w_scale)
    with wave.open(str(out / ".warmup.wav"), "wb") as w:  # first call pays for session start-up
        voice.synthesize_wav(items[0][1], w, syn_config=cfg)
    (out / ".warmup.wav").unlink()

    rows = []
    for name, text in items:
        spoken = modernise(text) if modernise else text
        path = out / f"{name}.wav"
        t0 = time.perf_counter()
        with wave.open(str(path), "wb") as w:
            voice.synthesize_wav(spoken, w, syn_config=cfg)
        wall = time.perf_counter() - t0
        with wave.open(str(path), "rb") as w:
            audio = w.getnframes() / w.getframerate()
            rate = w.getframerate()
        rows.append(dict(file=path.name, text=text, spoken=spoken, audio_s=round(audio, 3), wall_s=round(wall, 3)))

    audio = sum(r["audio_s"] for r in rows)
    wall = sum(r["wall_s"] for r in rows)
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        cpu = platform.processor()
    # the settings that were used: the option if one was given, else what the voice's .onnx.json stores
    used = lambda given, name: given if given is not None else getattr(voice.config, name, None)
    manifest = dict(voice=pathlib.Path(a.voice).name, threads=a.threads, cpu=cpu, sample_rate=rate,
                    length_scale=used(a.length_scale, "length_scale"), noise_scale=used(a.noise_scale, "noise_scale"),
                    noise_w_scale=used(a.noise_w_scale, "noise_w_scale"),
                    modernise=a.modernise, files=len(rows), audio_s=round(audio, 2), wall_s=round(wall, 2),
                    rtf=round(wall / audio, 4), items=rows)
    json.dump(manifest, open(out / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(rows)} files, {audio:.1f} s of audio in {wall:.1f} s on {a.threads} thread(s): RTF {wall / audio:.3f}")
    if a.zip:
        z = out.with_suffix(".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
            for r in rows:
                f.write(out / r["file"], r["file"])
            f.write(out / "manifest.json", "manifest.json")  # the texts and the settings of the run
        print("wrote", z)


if __name__ == "__main__":
    main()
