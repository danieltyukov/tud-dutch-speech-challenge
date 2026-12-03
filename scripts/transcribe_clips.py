#!/usr/bin/env python
"""Whisper transcripts of training clips, to check that a clip says its text.

Two uses. A restoration model rebuilds the waveform from learned features and can change
a sound, so every restored clip that goes into a training set is checked. And the corpus
itself has clips whose text is not what is read (a skipped word, a cut inside a sentence),
which the transcript similarity of the corpus lets pass when the difference is short.

Each clip is transcribed with faster-whisper, and the transcript is compared with the
training text in two ways:

  cer   character error rate against the book text (lower case, no punctuation).
        Whisper writes old spelling for the original recordings and modern spelling for
        the restored ones, so this number is not comparable between versions.
  per   phoneme error rate: the training text (after scripts/textnorm_nl.py) and the
        transcript both go through espeak-ng, the phonemizer Piper trains with, and the
        phoneme strings are compared without stress marks. "zoo" and "zo" are the same
        phonemes, a missing or changed word is not. This is the number to filter on:
        it says whether the phonemes the voice is trained on are what the reader says.

Writes data/curation/asr_VERSION.parquet (asr.parquet for the originals). Clips already in
the table are skipped. --part NAME writes asr_VERSION.partNAME.parquet instead, so that two
jobs can transcribe at the same time without writing the same file; the set builder reads
the table and all its parts.

    python scripts/transcribe_clips.py --version sidon --top-hours 15     # the best 15 h per reader
    python scripts/transcribe_clips.py --top-hours 15 --like sidon        # the same clips, originals
    python scripts/transcribe_clips.py --version sidon --set r1724-8h-edge

faster-whisper runs on the GPU when it finds one. Its CUDA libraries are the ones
PyTorch installs, so put them on the library path first:
    export LD_LIBRARY_PATH=$(python -c "import nvidia.cudnn, nvidia.cublas; print(nvidia.cudnn.__path__[0] + '/lib:' + nvidia.cublas.__path__[0] + '/lib')")
"""
import argparse
import pathlib
import re
import string
import unicodedata

import jiwer
import pandas as pd

from common import DATA
from eval_wer import CHAR_NORM, norm_text, transcribe
from textnorm_nl import apply_asr_evidence, modernise

_PUNCT = str.maketrans("", "", string.punctuation + "„”“’‘…«»")
_PHON_DROP = str.maketrans("", "", "ˈˌ .,;:!?-\n")
_espeak = None


def cer(ref, hyp):
    if not hyp.strip():
        return 1.0
    return float(jiwer.cer(ref, hyp, reference_transform=CHAR_NORM, hypothesis_transform=CHAR_NORM))


def phonemes(text):
    """The phoneme string espeak-ng (Dutch) gives for a text, without stress marks or pauses."""
    global _espeak
    if _espeak is None:
        from piper.phonemize_espeak import EspeakPhonemizer
        _espeak = EspeakPhonemizer()
    plain = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).lower().translate(_PUNCT)).strip()
    return "".join("".join(s) for s in _espeak.phonemize("nl", plain)).translate(_PHON_DROP)


def per(train_text, hyp):
    """Phoneme error rate of a transcript against the text the voice is trained on."""
    ref, got = phonemes(train_text), phonemes(hyp)
    if not ref or not got:
        return 1.0
    return float(jiwer.cer(ref, got))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--curation", default=str(DATA / "curation"))
    ap.add_argument("--version", default=None, help="clips in wav-VERSION, table asr_VERSION.parquet; default: the originals")
    ap.add_argument("--set", help="only the clips of data/piper/SET/metadata.csv")
    ap.add_argument("--top-hours", type=float, help="only the best hours per reader by UTMOS of --like (or of this version)")
    ap.add_argument("--like", default=None, help="choose the clips by the scores of this version")
    ap.add_argument("--speakers", nargs="+", type=int)
    ap.add_argument("--part", default=None, help="write asr_VERSION.partNAME.parquet, for a second job running side by side")
    ap.add_argument("--whisper", default="large-v3-turbo")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    cur = pathlib.Path(a.curation)
    sfx = f"_{a.version}" if a.version else ""
    wav = cur / (f"wav-{a.version}" if a.version else "wav")
    out = cur / (f"asr{sfx}.part{a.part}.parquet" if a.part else f"asr{sfx}.parquet")
    cand = pd.read_parquet(cur / "candidates.parquet")[["id", "speaker_id", "text", "transcript_wav2vec"]]
    train_text = lambda r: modernise(apply_asr_evidence(r.text, r.transcript_wav2vec)[0])
    if a.speakers:
        cand = cand[cand.speaker_id.isin(a.speakers)]
    if a.set:
        lines = (DATA / "piper" / a.set / "metadata.csv").read_text(encoding="utf-8").splitlines()
        cand = cand[cand.id.isin({pathlib.Path(l.split("|", 1)[0]).stem for l in lines if l.strip()})]
    if a.top_hours:
        like = f"_{a.like}" if a.like else sfx
        q = pd.read_parquet(cur / f"utmos{like}.parquet").merge(pd.read_parquet(cur / f"metrics{like}.parquet")[["id", "out_dur"]], on="id")
        q = cand.merge(q, on="id").sort_values(["speaker_id", "utmos"], ascending=[True, False])
        q["cum_h"] = q.groupby("speaker_id").out_dur.cumsum() / 3600
        cand = cand[cand.id.isin(q[q.cum_h <= a.top_hours].id)]
    have = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["id", "transcript", "cer", "per"])
    if len(have) and ("per" not in have or have.per.isna().any()):
        # transcripts from before the phoneme comparison existed: compute it from what is stored
        texts = {r.id: train_text(r) for r in pd.read_parquet(cur / "candidates.parquet").itertuples()}
        have["per"] = [per(texts[i], t) for i, t in zip(have.id, have.transcript)]
        have.to_parquet(out, index=False)
        print(f"phoneme error rate added to {len(have)} stored transcripts", flush=True)
    done = set(have.id)
    for f in list(cur.glob(f"asr{sfx}.part*.parquet")) + [cur / f"asr{sfx}.parquet"]:
        if f != out and f.exists():
            done |= set(pd.read_parquet(f, columns=["id"]).id)      # transcribed by another job
    todo = cand[~cand.id.isin(done)]
    todo = todo[[(wav / str(s) / f"{i}.wav").exists() for i, s in zip(todo.id, todo.speaker_id)]]
    print(f"{len(todo)} clips to transcribe from {wav}, {len(have)} already in {out.name}", flush=True)
    if todo.empty:
        return

    from faster_whisper import WhisperModel

    dev = a.device
    if dev == "auto":
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = WhisperModel(a.whisper, device=dev, compute_type="float16" if dev == "cuda" else "int8", cpu_threads=a.threads)
    print(f"{a.whisper} on {dev}", flush=True)

    rows = []
    for k, r in enumerate(todo.itertuples(), 1):
        hyp = transcribe(model, wav / str(r.speaker_id) / f"{r.id}.wav")
        rows.append(dict(id=r.id, transcript=hyp.strip(), cer=cer(norm_text(r.text), hyp), per=per(train_text(r), hyp)))
        if k % 500 == 0 or k == len(todo):
            print(f"{k}/{len(todo)}", flush=True)
            tmp = out.with_suffix(".tmp")
            pd.concat([have, pd.DataFrame(rows)], ignore_index=True).to_parquet(tmp, index=False)
            tmp.replace(out)
    res = pd.read_parquet(out)
    print(f"{len(res)} transcripts -> {out}; mean CER {res.cer.mean():.4f}, mean PER {res.per.mean():.4f}, "
          f"share with PER over 0.05: {(res.per > 0.05).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
