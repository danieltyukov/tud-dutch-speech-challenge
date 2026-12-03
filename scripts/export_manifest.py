#!/usr/bin/env python
"""One table of every candidate clip with its measurements, for publishing the curation.

The training audio is public (CML-TTS Dutch, CC-BY 4.0), so the curation can be shared as
a list: which utterance of which shard, what was measured on it, which checks it passed,
the corrected text, and which training sets use it. With this table and
scripts/extract_audio.py anyone can rebuild a set from the public shards without
repeating the measurements.

Columns
  id, speaker_id        clip id (speaker_book_utterance as in CML-TTS) and reader
  shard, row            train shard of ylacombe/cml-tts (dutch) and the row inside it
  text, train_text      the book text, and the text after scripts/textnorm_nl.py
  text_source           for readers whose texts were repaired (scripts/repair_text.py,
                        speaker 496): book, book+heard, book-trimmed, whisper or dropped;
                        train_text is then the repaired text, empty for dropped clips
  levenshtein, wps      transcript similarity from the corpus, words per second
  out_dur               seconds, measured on the 22.05 kHz clip
  speech_db, noise_db, snr_db, clip_frac, hf_db, lead_s, trail_s
                        level and silence measurements (scripts/extract_audio.py)
  utmos                 predicted naturalness, UTMOS22 strong (scripts/score_utmos.py)
  edge_ok               first and last word of the text are what the recogniser heard
  *_restored, cer_restored
                        the same measurements on the restored version of the clip
                        (scripts/restore_audio.py) and the character error rate of its
                        Whisper transcript against the text, where they exist
  in_<set>              1 if the clip is in that training set (data/piper/<set>)

    python scripts/export_manifest.py --sets s1724-3h-edge s1724-20h --out release/curation.csv.gz
"""
import argparse
import pathlib

import pandas as pd

from build_trainset import edge_words_match
from common import DATA, ROOT
from textnorm_nl import apply_asr_evidence, modernise

KEEP = ["speech_db", "noise_db", "snr_db", "clip_frac", "hf_db", "lead_s", "trail_s", "out_dur"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--curation", default=str(DATA / "curation"))
    ap.add_argument("--version", default="sidon", help="restored version to add when its tables exist")
    ap.add_argument("--sets", nargs="*", default=[], help="training sets to mark; default: every set under data/piper")
    ap.add_argument("--out", default="release/curation.csv.gz", help="path under the repository")
    a = ap.parse_args()

    cur = pathlib.Path(a.curation)
    df = pd.read_parquet(cur / "candidates.parquet")
    df = df.merge(pd.read_parquet(cur / "metrics.parquet")[["id"] + KEEP], on="id")
    df = df.merge(pd.read_parquet(cur / "utmos.parquet"), on="id")
    df["edge_ok"] = [int(edge_words_match(t, h)) for t, h in zip(df.text, df.transcript_wav2vec)]
    df["train_text"] = [modernise(apply_asr_evidence(t, h)[0]) for t, h in zip(df.text, df.transcript_wav2vec)]

    v = a.version
    if v and (cur / f"metrics_{v}.parquet").exists():
        r = pd.read_parquet(cur / f"metrics_{v}.parquet")[["id", "noise_db", "snr_db", "hf_db", "lead_s", "trail_s"]]
        if (cur / f"utmos_{v}.parquet").exists():
            r = r.merge(pd.read_parquet(cur / f"utmos_{v}.parquet"), on="id", how="left")
        r = r.rename(columns={c: f"{c}_restored" for c in r.columns if c != "id"})
        df = df.merge(r, on="id", how="left")
        if (cur / f"asr_{v}.parquet").exists():
            asr = pd.read_parquet(cur / f"asr_{v}.parquet")[["id", "cer"]].rename(columns={"cer": "cer_restored"})
            df = df.merge(asr, on="id", how="left")

    fix = cur / f"text_repair_{v}.parquet"
    if v and fix.exists():
        t = pd.read_parquet(fix)[["id", "source", "train_text"]].rename(columns={"source": "text_source", "train_text": "repaired"})
        df = df.merge(t, on="id", how="left")
        has = df.text_source.notna()
        df.loc[has, "train_text"] = [modernise(x) if isinstance(x, str) else "" for x in df.loc[has, "repaired"]]
        df = df.drop(columns="repaired")

    sets = a.sets or sorted(p.name for p in (DATA / "piper").iterdir() if (p / "metadata.csv").exists())
    for name in sets:
        lines = (DATA / "piper" / name / "metadata.csv").read_text(encoding="utf-8").splitlines()
        ids = {pathlib.Path(l.split("|", 1)[0]).stem for l in lines if l.strip()}
        df[f"in_{name}"] = df.id.isin(ids).astype(int)

    df = df.drop(columns=["transcript_wav2vec", "sidx", "duration", "num_words"], errors="ignore")
    first = ["id", "speaker_id", "shard", "row", "text", "train_text"] + (["text_source"] if "text_source" in df.columns else [])
    df = df[first + [c for c in df.columns if c not in first]].sort_values("id")
    num = df.select_dtypes("float").columns
    df[num] = df[num].round(4)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} clips, {df.out_dur.sum() / 3600:.1f} h, {len(df.columns)} columns -> {out} "
          f"({out.stat().st_size / 1e6:.1f} MB)")
    for name in sets:
        c = df[df[f'in_{name}'] == 1]
        print(f"  {name}: {len(c)} clips, {c.out_dur.sum() / 3600:.2f} h, mean UTMOS {c.utmos.mean():.2f}")


if __name__ == "__main__":
    main()
