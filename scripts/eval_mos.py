"""Predicted naturalness (UTMOS22 strong, 1 to 5) of Piper voices on the test sentences.

Uses the same tarepan/SpeechMOS predictor that piper.train logs as val_mos, so training
curves and this table are on one scale. Scores every voice in voices/ (plus any --extra
onnx) on data/test_sentences_nl.txt, and with --reference the human recordings that
eval_wer.py cached under reports/wer/reference. Writes reports/mos.json.

    python scripts/eval_mos.py --reference --extra runs/smoke/nl_NL-smoke3619-medium.onnx
    python scripts/eval_mos.py --reference --cml --wer-dir wer200 --out mos200.json --voice A --voice B

--cml also scores the wavs eval_wer.py synthesised for each voice. Those are the CML-TTS
test sentences, the same texts as the human recordings, and with --n 200 there five times
as many as the 40 test sentences, which matters when voices differ by less than 0.1.
"""
import argparse
import glob
import io
import json
import os
import wave

import numpy as np
import soundfile as sf
import torch
from piper import PiperVoice
from tqdm import tqdm

from common import DATA, REPORTS, VOICES, load_voice


def load_predictor():
    m = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
    return m.eval()


@torch.inference_mode()
def score_wav(m, data, sr):
    x = torch.tensor(np.asarray(data, dtype=np.float32)).reshape(1, -1)
    return float(m(x, sr))


def synth_bytes(voice, text, cfg=None):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w, syn_config=cfg)
    buf.seek(0)
    return sf.read(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", default=str(DATA / "test_sentences_nl.txt"))
    ap.add_argument("--extra", action="append", default=[], help="additional .onnx voices")
    ap.add_argument("--reference", action="store_true", help="score reports/wer/reference/*.wav")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--voice", action="append", default=[], help="voice name without .onnx; default: all in voices/")
    ap.add_argument("--wer-dir", default="wer", help="folder under reports/ written by eval_wer.py")
    ap.add_argument("--cml", action="store_true", help="also score each voice's wavs in that folder")
    ap.add_argument("--out", default="mos.json", help="file name under reports/")
    a = ap.parse_args()
    wer_dir = REPORTS / a.wer_dir
    torch.set_num_threads(a.threads)
    sentences = [l.strip() for l in open(a.sentences, encoding="utf-8") if l.strip()]
    m = load_predictor()
    out = {}
    if a.reference:
        refs = sorted(glob.glob(str(wer_dir / "reference" / "*.wav")))
        s = [score_wav(m, *sf.read(p)) for p in tqdm(refs, desc="reference")]
        out["reference (human, CML-TTS test)"] = dict(mean=round(float(np.mean(s)), 3), std=round(float(np.std(s)), 3), n=len(s))
    # NAME@N is speaker N of a voice with several speakers (scripts/common.py, load_voice)
    specs = list(a.voice) or [f[:-5] for f in sorted(os.listdir(VOICES)) if f.endswith(".onnx")]
    for p in specs + a.extra:
        if p.endswith(".onnx"):
            name, voice, cfg = os.path.basename(p)[:-5], PiperVoice.load(p), None
        else:
            voice, cfg, name = load_voice(p)
        s = [score_wav(m, *synth_bytes(voice, t, cfg)) for t in tqdm(sentences, desc=name)]
        out[name] = dict(mean=round(float(np.mean(s)), 3), std=round(float(np.std(s)), 3), n=len(s))
        wavs = sorted(glob.glob(str(wer_dir / name / "*.wav"))) if a.cml else []
        if wavs:
            c = [score_wav(m, *sf.read(w)) for w in tqdm(wavs, desc=name + " (CML)")]
            out[name].update(cml_mean=round(float(np.mean(c)), 3), cml_std=round(float(np.std(c)), 3), cml_n=len(c))
    print(f"\n{'voice':40s} {'UTMOS':>6s} {'std':>5s}" + (f" {'CML':>6s} {'std':>5s} {'n':>4s}" if a.cml else ""))
    for k, v in sorted(out.items(), key=lambda kv: -kv[1]["mean"]):
        cml = f" {v['cml_mean']:6.3f} {v['cml_std']:5.3f} {v['cml_n']:4d}" if "cml_mean" in v else ""
        print(f"{k:40s} {v['mean']:6.3f} {v['std']:5.3f}{cml}")
    REPORTS.mkdir(exist_ok=True)
    json.dump(out, open(REPORTS / a.out, "w"), indent=1)
    print("wrote", REPORTS / a.out)


if __name__ == "__main__":
    main()
