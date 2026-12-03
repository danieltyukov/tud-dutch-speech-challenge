"""Download CML-TTS Dutch parquet shards from HuggingFace into data/cml-tts-nl.

The Dutch train split is 373 shards of about 0.27 GB (129 GB total), so pull it in
slices. dev and test are 6 shards each (about 2.2 GB per split).

    python scripts/download_shards.py --split dev --split test
    python scripts/download_shards.py --split train --first 20
    python scripts/download_shards.py --split train --range 100 140
"""
import argparse

from huggingface_hub import snapshot_download

from common import DATA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", action="append", default=[], choices=["train", "dev", "test"])
    ap.add_argument("--first", type=int, help="train only: first N shards")
    ap.add_argument("--range", nargs=2, type=int, metavar=("START", "END"), help="train only: shard index range [START, END)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if not a.split:
        a.split = ["dev", "test"]
    patterns = []
    for s in a.split:
        if s == "train" and (a.first or a.range):
            lo, hi = (0, a.first) if a.first else tuple(a.range)
            patterns += [f"dutch/train-{i:05d}-of-00373-*" for i in range(lo, hi)]
        else:
            patterns.append(f"dutch/{s}-*")
    snapshot_download(
        "ylacombe/cml-tts",
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=str(DATA / "cml-tts-nl"),
        max_workers=a.workers,
    )
    print("done:", len(patterns), "patterns into", DATA / "cml-tts-nl")


if __name__ == "__main__":
    main()
