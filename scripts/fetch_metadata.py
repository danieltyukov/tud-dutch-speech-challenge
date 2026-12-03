"""Fetch the non-audio columns of every CML-TTS Dutch shard.

Reads only the metadata column chunks (text, speaker_id, levenshtein, duration, ...)
over HTTP range requests through HfFileSystem, so the 129 GB train split costs a few
hundred MB of traffic and no disk. Shards already under data/cml-tts-nl are read from
disk. Output: data/metadata/{train,dev,test}.parquet and all.parquet.

    python scripts/fetch_metadata.py --workers 8
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tqdm import tqdm

from common import META, META_COLS, SHARDS

REPO = "datasets/ylacombe/cml-tts"


def read_shard(fs: HfFileSystem, path: str) -> pa.Table:
    name = path.split("/")[-1]
    local = SHARDS / name
    if local.exists():
        t = pq.read_table(local, columns=META_COLS)
    else:
        with fs.open(f"{REPO}/{path}", "rb", cache_type="none") as f:
            t = pq.read_table(f, columns=META_COLS, pre_buffer=True)
    n = t.num_rows
    t = t.append_column("shard", pa.array([name] * n))
    t = t.append_column("row", pa.array(range(n), type=pa.int32()))
    t = t.append_column("split", pa.array([name.split("-")[0]] * n))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--split", action="append", default=[], choices=["train", "dev", "test"])
    a = ap.parse_args()
    splits = a.split or ["dev", "test", "train"]
    fs = HfFileSystem()
    paths = [p["name"].split(f"{REPO}/")[1] for p in fs.ls(f"{REPO}/dutch", detail=True)]
    paths = [p for p in paths if p.endswith(".parquet") and p.split("/")[-1].split("-")[0] in splits]
    META.mkdir(parents=True, exist_ok=True)
    tables = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(read_shard, fs, p): p for p in paths}
        for fut in tqdm(as_completed(futs), total=len(futs), unit="shard"):
            tables.append(fut.result())
    all_t = pa.concat_tables(tables)
    for s in splits:
        part = all_t.filter(pa.compute.equal(all_t["split"], s))
        pq.write_table(part, META / f"{s}.parquet")
        print(f"{s}: {part.num_rows} rows, {sum(part['duration'].to_pylist())/3600:.1f} h")
    pq.write_table(all_t, META / "all.parquet")
    print("wrote", META)


if __name__ == "__main__":
    main()
