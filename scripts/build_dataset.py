"""Turn local CML-TTS Dutch shards into a Piper training set.

Writes data/piper/<name>/wav/*.wav (22.05 kHz mono 16-bit) and metadata.csv in Piper's
multi-speaker format `file|speaker|text`. Filters: levenshtein >= --min-lev, duration in
[--min-dur, --max-dur], optional speaker allowlist and a cap on hours per speaker.

    python scripts/build_dataset.py --name dev-smoke --split dev
    python scripts/build_dataset.py --name top8 --split train --speakers 1234 5678 --max-hours 6
"""
import argparse
import io

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from tqdm import tqdm

from common import DATA, local_shards

TARGET_SR = 22050


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--speakers", nargs="*", type=int, default=None)
    ap.add_argument("--min-lev", type=float, default=0.9)
    ap.add_argument("--min-dur", type=float, default=1.0)
    ap.add_argument("--max-dur", type=float, default=15.0)
    ap.add_argument("--max-hours", type=float, default=None, help="cap per speaker")
    ap.add_argument("--single-speaker", action="store_true", help="write `file|text` instead")
    a = ap.parse_args()

    out = DATA / "piper" / a.name
    (out / "wav").mkdir(parents=True, exist_ok=True)
    secs = {}
    n = 0
    with open(out / "metadata.csv", "w", encoding="utf-8") as meta:
        for shard in tqdm(local_shards(a.split), unit="shard"):
            pf = pq.ParquetFile(shard)
            for rg in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(rg).to_pylist()
                for i, r in enumerate(tbl):
                    spk = r["speaker_id"]
                    if a.speakers and spk not in a.speakers:
                        continue
                    if r["levenshtein"] < a.min_lev or not (a.min_dur <= r["duration"] <= a.max_dur):
                        continue
                    if a.max_hours and secs.get(spk, 0) >= a.max_hours * 3600:
                        continue
                    y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
                    if y.ndim > 1:
                        y = y.mean(axis=1)
                    if sr != TARGET_SR:
                        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR, res_type="soxr_hq")
                    fname = f"{shard.stem.split('-')[0]}_{shard.stem.split('-')[1]}_{rg:02d}_{i:04d}.wav"
                    sf.write(out / "wav" / fname, y, TARGET_SR, subtype="PCM_16")
                    text = r["text"].replace("|", " ").replace("\n", " ").strip()
                    meta.write(f"{fname}|{text}\n" if a.single_speaker else f"{fname}|{spk}|{text}\n")
                    secs[spk] = secs.get(spk, 0) + len(y) / TARGET_SR
                    n += 1
    print(f"{n} utterances, {sum(secs.values())/3600:.2f} h, {len(secs)} speakers -> {out}")


if __name__ == "__main__":
    main()
