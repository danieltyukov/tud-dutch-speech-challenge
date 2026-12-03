"""Inference settings of one voice against predicted naturalness and Whisper WER.

A Piper voice has three numbers that are chosen at synthesis time and stored in its
.onnx.json: length_scale (speaking rate, above 1 is slower), noise_scale (variation fed to
the decoder) and noise_w (variation of the phoneme durations). Changing them needs no
training, so this scores a grid of them on the same sentences as eval_mos.py and
eval_wer.py.

    python scripts/sweep_inference.py nl_NL-s1724-plain-last-medium \
        --length 1.0 1.1 1.2 --noise 0.667 0.5 0.333 --noise-w 0.8 0.5
    python scripts/sweep_inference.py VOICE --no-wer        # UTMOS only, much faster

Writes reports/sweep/<voice>.json, one row per setting: UTMOS mean and std on the test
sentences, seconds of audio for them, and WER and CER on the CML-TTS test sentences.
Synthesis draws its noise inside the ONNX graph, where it cannot be seeded from here, so
two runs of one setting differ a little. Read differences of a few hundredths as noise.
"""
import argparse
import io
import itertools
import json
import tempfile
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from piper import PiperVoice
from piper.config import SynthesisConfig

from common import DATA, REPORTS, VOICES
from eval_mos import load_predictor, score_wav


def synth(voice, text, cfg):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w, syn_config=cfg)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("voice", help="voice name in voices/, without .onnx")
    ap.add_argument("--length", nargs="+", type=float, default=[1.0, 1.1, 1.2])
    ap.add_argument("--noise", nargs="+", type=float, default=[0.667, 0.5, 0.333])
    ap.add_argument("--noise-w", nargs="+", type=float, default=[0.8])
    ap.add_argument("--sentences", default=str(DATA / "test_sentences_nl.txt"))
    ap.add_argument("--n", type=int, default=40, help="CML-TTS test sentences for WER")
    ap.add_argument("--whisper", default="large-v3-turbo")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-wer", action="store_true")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    voice = PiperVoice.load(VOICES / f"{a.voice}.onnx")
    predictor = load_predictor()
    sentences = [l.strip() for l in open(a.sentences, encoding="utf-8") if l.strip()]
    if not a.no_wer:
        from faster_whisper import WhisperModel

        from eval_wer import norm_text, pick, score, transcribe

        rows = pick(a.n, "test", 0)
        refs = [norm_text(t) for t in rows.text]
        whisper = WhisperModel(a.whisper, device="cpu", compute_type="int8", cpu_threads=a.threads)

    out = []
    for length, noise, noise_w in itertools.product(a.length, a.noise, a.noise_w):
        cfg = SynthesisConfig(length_scale=length, noise_scale=noise, noise_w_scale=noise_w)
        scores, seconds = [], 0.0
        for text in sentences:
            data, sr = sf.read(io.BytesIO(synth(voice, text, cfg)))
            scores.append(score_wav(predictor, data, sr))
            seconds += len(data) / sr
        row = dict(length_scale=length, noise_scale=noise, noise_w=noise_w,
                   utmos=round(float(np.mean(scores)), 3), utmos_std=round(float(np.std(scores)), 3),
                   audio_s=round(seconds, 1))
        if not a.no_wer:
            hyps = []
            with tempfile.TemporaryDirectory() as tmp:
                for i, text in enumerate(rows.text):
                    p = Path(tmp) / f"{i:04d}.wav"
                    p.write_bytes(synth(voice, text, cfg))
                    hyps.append(transcribe(whisper, p))
            row.update(score(refs, hyps))
        out.append(row)
        print(row, flush=True)

    dest = REPORTS / "sweep"
    dest.mkdir(parents=True, exist_ok=True)
    json.dump(dict(voice=a.voice, sentences=len(sentences), wer_sentences=None if a.no_wer else a.n,
                   rows=out), open(dest / f"{a.voice}.json", "w"), indent=1)
    print(f"\n{'length':>6s} {'noise':>6s} {'noise_w':>7s} {'UTMOS':>6s} {'audio s':>8s} {'WER':>6s} {'CER':>6s}")
    for r in sorted(out, key=lambda r: -r["utmos"]):
        print(f"{r['length_scale']:6.2f} {r['noise_scale']:6.3f} {r['noise_w']:7.2f} {r['utmos']:6.3f} "
              f"{r['audio_s']:8.1f} {r.get('wer', float('nan')):6.3f} {r.get('cer', float('nan')):6.3f}")
    print("wrote", dest / f"{a.voice}.json")


if __name__ == "__main__":
    main()
