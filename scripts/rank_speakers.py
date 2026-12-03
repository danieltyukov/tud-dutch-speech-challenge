"""Rank CML-TTS Dutch speakers for training-set curation.

Per speaker: utterances, raw hours, clean hours (levenshtein >= 0.9 and 1 to 15 s),
mean and 10th-percentile levenshtein, words per second, and a heuristic share of
utterances with pre-1947 spelling ("den", "zoo", "-sch" endings), which LibriVox
Dutch is full of. Reads data/metadata/*.parquet from fetch_metadata.py, or the local
dev and test shards if that has not been run.

    python scripts/rank_speakers.py --split train --top 15
"""
import argparse
import re

import pandas as pd

from common import META, REPORTS, clean_mask, read_local_metadata

ARCHAIC = re.compile(r"\b(den|zoo|eene?|wij|gij|mensch\w*|\w+isch\b|\w+sch)\b", re.IGNORECASE)


def load(split):
    p = META / f"{split}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return read_local_metadata(split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--min-lev", type=float, default=0.9)
    a = ap.parse_args()
    df = load(a.split)
    df["clean"] = clean_mask(df, min_lev=a.min_lev)
    df["archaic"] = df.text.str.contains(ARCHAIC)
    df["wps"] = df.num_words / df.duration
    g = df.groupby("speaker_id")
    out = pd.DataFrame({
        "utts": g.size(),
        "hours": g.duration.sum() / 3600,
        "clean_hours": df[df.clean].groupby("speaker_id").duration.sum() / 3600,
        "lev_mean": g.levenshtein.mean(),
        "lev_p10": g.levenshtein.quantile(0.10),
        "clean_frac": g.clean.mean(),
        "wps": g.wps.median(),
        "archaic_frac": g.archaic.mean(),
        "dur_median": g.duration.median(),
    }).fillna(0).sort_values("clean_hours", ascending=False)
    REPORTS.mkdir(exist_ok=True)
    out.round(3).to_csv(REPORTS / f"speakers_{a.split}.csv")
    pd.set_option("display.width", 200)
    print(f"{a.split}: {len(df)} utts, {df.duration.sum()/3600:.1f} h raw, "
          f"{df[df.clean].duration.sum()/3600:.1f} h clean, {out.shape[0]} speakers")
    print(out.head(a.top).round(3).to_string())
    print("wrote", REPORTS / f"speakers_{a.split}.csv")


if __name__ == "__main__":
    main()
