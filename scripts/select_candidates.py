"""Pick candidate training utterances from the train metadata, before any audio is fetched.

Keeps utterances of the chosen readers whose transcript matches the audio (wav2vec
similarity), whose length suits VITS training, and whose speaking rate is not an outlier
for that reader (a rate far off the reader's norm usually means a bad segment boundary).
Writes data/curation/candidates.parquet, one row per utterance with a stable id
`<speaker>_<shard index>_<row in shard>`.

    python scripts/select_candidates.py --speakers 2450 1724 1666 --min-lev 0.95
"""
import argparse
import pathlib

import pandas as pd

from common import DATA, META


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakers", nargs="+", type=int, default=[2450, 1724, 1666])
    ap.add_argument("--min-lev", type=float, default=0.95)
    ap.add_argument("--min-dur", type=float, default=2.5)
    ap.add_argument("--max-dur", type=float, default=12.0)
    ap.add_argument("--min-words", type=int, default=4)
    ap.add_argument("--rate-quantiles", nargs=2, type=float, default=[0.02, 0.98])
    ap.add_argument("--out", default=str(DATA / "curation" / "candidates.parquet"))
    a = ap.parse_args()

    df = pd.read_parquet(META / "train.parquet")
    df = df[df.speaker_id.isin(a.speakers)].copy()
    df["sidx"] = df["shard"].str.extract(r"train-(\d+)-of")[0].astype(int)
    df["wps"] = df.num_words / df.duration
    g = df.groupby("speaker_id").wps
    lo, hi = g.transform(lambda s: s.quantile(a.rate_quantiles[0])), g.transform(lambda s: s.quantile(a.rate_quantiles[1]))

    keep = (df.levenshtein >= a.min_lev) & df.duration.between(a.min_dur, a.max_dur)
    keep &= df.num_words >= a.min_words
    keep &= ~df.text.str.contains(r"\d")
    keep &= df.wps.between(lo, hi)
    out = df[keep].copy()
    out["id"] = [f"{s}_{i:03d}_{r:04d}" for s, i, r in zip(out.speaker_id, out.sidx, out.row)]
    cols = ["id", "speaker_id", "shard", "sidx", "row", "text", "transcript_wav2vec", "levenshtein", "duration", "num_words", "wps"]
    path = pathlib.Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out[cols].to_parquet(path, index=False)

    print(f"{len(out)} candidates, {out.duration.sum() / 3600:.1f} h, in {out.sidx.nunique()} shards -> {path}")
    s = out.groupby("speaker_id").agg(utts=("id", "size"), hours=("duration", lambda d: d.sum() / 3600), lev=("levenshtein", "mean"), wps=("wps", "median"))
    print(s.round(2).to_string())


if __name__ == "__main__":
    main()
