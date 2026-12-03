"""Intelligibility of a Piper voice: Whisper WER on CML-TTS Dutch test sentences.

Picks clean test utterances (levenshtein >= 0.9, 5 to 30 words), synthesises them with
each voice, transcribes with faster-whisper (CPU, int8) and scores WER and CER against
the text after light normalisation. --reference also transcribes the original human
recordings, which is the ceiling: a voice cannot be expected to beat it.

    python scripts/eval_wer.py --n 50 --reference
    python scripts/eval_wer.py --n 200 --voice nl_NL-pim-medium --whisper large-v3-turbo
    python scripts/eval_wer.py --n 200 --out wer200 --reference --voice A --voice B

Forty sentences are about 630 words, and synthesis is random: the same voice scored twice
moved by up to 0.02 in WER (16 Nov 2026). Use --n 200 with its own --out folder when
voices closer than that have to be told apart.
"""
import argparse
import io
import json
import os
import pathlib
import re
import shutil
import unicodedata
import wave

import jiwer
import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from faster_whisper import WhisperModel
from piper import PiperVoice
from tqdm import tqdm

from common import REPORTS, SHARDS, VOICES, load_voice, read_local_metadata

NORM = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfWords(),
])
CHAR_NORM = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfChars(),
])


def norm_text(s):
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"\s+", " ", s)


def pick(n, split, seed):
    df = read_local_metadata(split)
    df = df[(df.levenshtein >= 0.9) & (df.num_words.between(5, 30))]
    return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)


def synth(voice, text, out_path, lead=0.0, cfg=None):
    with wave.open(str(out_path), "wb") as w:
        voice.synthesize_wav(text, w, syn_config=cfg)
    if lead > 0:
        # silence in front of the speech: a recogniser can lose the first word of audio
        # that starts without any (see scripts/analyze_wer.py)
        y, sr = sf.read(str(out_path), dtype="int16")
        sf.write(str(out_path), np.concatenate([np.zeros(int(lead * sr), dtype=y.dtype), y]), sr, subtype="PCM_16")


def original_audio(row, out_path):
    t = pq.ParquetFile(SHARDS / row.shard)
    # locate the row group holding this row
    start = 0
    for rg in range(t.metadata.num_row_groups):
        n = t.metadata.row_group(rg).num_rows
        if start + n > row.row:
            tbl = t.read_row_group(rg, columns=["audio"])
            b = tbl.column("audio")[row.row - start].as_py()["bytes"]
            data, sr = sf.read(io.BytesIO(b))
            sf.write(out_path, data, sr)
            return
        start += n


def transcribe(model, path):
    # Decode here and hand Whisper the samples: faster-whisper's own file decoding goes
    # through PyAV, and faster-whisper 1.2.1 breaks with PyAV 15 and later.
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000, res_type="soxr_hq")
    segs, _ = model.transcribe(y, language="nl", beam_size=5, vad_filter=False)
    return " ".join(s.text for s in segs)


def score(refs, hyps):
    return dict(wer=round(jiwer.wer(refs, hyps, reference_transform=NORM, hypothesis_transform=NORM), 4),
                cer=round(jiwer.cer(refs, hyps, reference_transform=CHAR_NORM, hypothesis_transform=CHAR_NORM), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--voice", action="append", default=[],
                    help="voice name without .onnx, NAME@N for speaker N of a voice with several; default: all in voices/")
    ap.add_argument("--whisper", default="large-v3-turbo")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--reference", action="store_true", help="also score the original recordings")
    ap.add_argument("--out", default="wer", help="folder under reports/ for the wavs and summary.json")
    ap.add_argument("--lead", type=float, default=0.0, help="seconds of silence put in front of every synthesised wav")
    ap.add_argument("--from", dest="source",
                    help="folder with NNNN.wav and transcripts.json (scripts/holdout_set.py): score on these texts, with "
                         "these recordings as the reference, instead of sentences of the CML-TTS test split")
    a = ap.parse_args()

    if a.source:
        import pandas as pd

        src = pathlib.Path(a.source)
        held = json.load(open(src / "transcripts.json", encoding="utf-8"))[: a.n]
        rows = pd.DataFrame(dict(text=[r["ref"] for r in held]))
    else:
        rows = pick(a.n, a.split, a.seed)
    refs = [norm_text(t) for t in rows.text]
    out_dir = REPORTS / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    model = WhisperModel(a.whisper, device="cpu", compute_type="int8", cpu_threads=a.threads)
    meta = dict(n=len(rows), source=str(a.source), whisper=a.whisper) if a.source else dict(n=len(rows), split=a.split, seed=a.seed, whisper=a.whisper)
    if a.lead:
        meta["lead"] = a.lead
    summary = {}
    prev = out_dir / "summary.json"
    if a.voice and prev.exists():
        # scoring selected voices: keep the rows of an earlier run on the same sentences
        old = json.load(open(prev))
        if old.get("_meta") == meta:
            summary = {k: v for k, v in old.items() if k != "_meta"}

    if a.reference:
        d = out_dir / "reference"
        d.mkdir(exist_ok=True)
        hyps = []
        for i, row in tqdm(rows.iterrows(), total=len(rows), desc="reference"):
            p = d / f"{i:04d}.wav"
            if not p.exists():
                if a.source:
                    shutil.copyfile(src / f"{i:04d}.wav", p)
                else:
                    original_audio(row, p)
            hyps.append(transcribe(model, p))
        summary["reference"] = score(refs, hyps)
        json.dump([dict(ref=r, hyp=h) for r, h in zip(refs, hyps)], open(d / "transcripts.json", "w"), ensure_ascii=False, indent=1)
        print("reference", summary["reference"])

    voices = a.voice or [f[:-5] for f in sorted(os.listdir(VOICES)) if f.endswith(".onnx")]
    for spec in voices:
        voice, cfg, name = load_voice(spec)
        d = out_dir / name
        d.mkdir(exist_ok=True)
        hyps = []
        for i, row in tqdm(rows.iterrows(), total=len(rows), desc=name):
            p = d / f"{i:04d}.wav"
            synth(voice, row.text, p, a.lead, cfg)
            hyps.append(transcribe(model, p))
        summary[name] = score(refs, hyps)
        json.dump([dict(ref=r, hyp=h) for r, h in zip(refs, hyps)], open(d / "transcripts.json", "w"), ensure_ascii=False, indent=1)
        print(name, summary[name])

    summary["_meta"] = meta
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)
    print("\nwrote", out_dir / "summary.json")


if __name__ == "__main__":
    main()
