"""Fetch the train shards and write the candidate utterances as 22.05 kHz wavs with measurements.

For every row in data/curation/candidates.parquet: decode the audio from its CML-TTS
shard, mix to mono, resample to 22.05 kHz, measure it, level it and write
data/curation/wav/<speaker>/<id>.wav (16-bit). Shards are downloaded one at a time by a
pool of workers and deleted again unless --keep-shards, so the full 129 GB never has to sit
on disk. One metrics file per shard makes the run resumable.

Measurements (taken before levelling):
  speech_db, noise_db   95th and 5th percentile of 25 ms frame energy, dBFS
  snr_db                their difference: a floor-to-speech estimate, good for ranking
                        utterances of one reader, not an absolute SNR
  peak, clip_frac       sample peak and share of samples at full scale
  hf_db                 energy above 5 kHz relative to the total, dB (band-limited
                        recordings score low)
  lead_s, trail_s       silence before the first and after the last speech frame

Levelling: gain so that speech_db lands on --target-db, capped so the peak stays under 0.97.

    python scripts/extract_audio.py --workers 24
    python scripts/extract_audio.py --workers 4 --limit-shards 2      # smoke test
"""
import argparse
import io
import os
import pathlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from common import DATA

SR = 22050
REPO = "ylacombe/cml-tts"


def frame_db(y, sr, win=0.025, hop=0.010):
    n, h = int(win * sr), int(hop * sr)
    if len(y) < n:
        return np.array([-100.0])
    frames = np.lib.stride_tricks.sliding_window_view(y, n)[::h]
    return 10 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)


def measure(y, sr):
    db = frame_db(y, sr)
    noise_db, speech_db = np.percentile(db, [5, 95])
    speech = np.flatnonzero(db > speech_db - 35)
    lead = float(speech[0] * 0.010) if len(speech) else 0.0
    trail = float((len(db) - 1 - speech[-1]) * 0.010) if len(speech) else 0.0
    spec = np.abs(np.fft.rfft(y.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(y), 1 / sr)
    hf = 10 * np.log10((spec[freqs >= 5000].sum() + 1e-20) / (spec.sum() + 1e-20))
    return dict(
        speech_db=float(speech_db), noise_db=float(noise_db), snr_db=float(speech_db - noise_db),
        peak=float(np.max(np.abs(y))), clip_frac=float(np.mean(np.abs(y) >= 0.999)),
        hf_db=float(hf), lead_s=lead, trail_s=trail, out_dur=len(y) / sr,
    )


def do_shard(name, sidx, rows, ids, speakers, out_dir, shard_dir, keep, target_db):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    import librosa
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    mpath = out_dir / "metrics" / f"{sidx:03d}.parquet"
    if mpath.exists():
        return sidx, 0, "skip"
    path = hf_hub_download(REPO, f"dutch/{name}", repo_type="dataset", local_dir=str(shard_dir))
    want = {r: (i, s) for r, i, s in zip(rows, ids, speakers)}
    pf = pq.ParquetFile(path)
    recs, offset = [], 0
    for rg in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        local = [r for r in want if offset <= r < offset + n]
        if local:
            audio = pf.read_row_group(rg, columns=["audio"]).column("audio")
            for r in local:
                uid, spk = want[r]
                y, sr = sf.read(io.BytesIO(audio[r - offset].as_py()["bytes"]), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                if sr != SR:
                    y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
                m = measure(y, SR)
                gain = 10 ** ((target_db - m["speech_db"]) / 20)
                gain = min(gain, 0.97 / max(m["peak"], 1e-6))
                d = out_dir / "wav" / str(spk)
                d.mkdir(parents=True, exist_ok=True)
                sf.write(d / f"{uid}.wav", np.clip(y * gain, -1.0, 1.0), SR, subtype="PCM_16")
                recs.append(dict(id=uid, src_sr=sr, gain_db=float(20 * np.log10(gain)), **m))
        offset += n
    mpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = mpath.with_suffix(".tmp")
    pd.DataFrame(recs).to_parquet(tmp, index=False)
    tmp.rename(mpath)
    if not keep:
        os.remove(path)
    return sidx, len(recs), "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=str(DATA / "curation" / "candidates.parquet"))
    ap.add_argument("--out", default=str(DATA / "curation"))
    ap.add_argument("--shard-dir", default=str(DATA / "cml-tts-nl"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit-shards", type=int, default=None)
    ap.add_argument("--keep-shards", action="store_true")
    ap.add_argument("--target-db", type=float, default=-20.0, help="speech level after levelling, dBFS")
    a = ap.parse_args()

    out_dir, shard_dir = pathlib.Path(a.out), pathlib.Path(a.shard_dir)
    cand = pd.read_parquet(a.candidates)
    groups = [(name, int(g.sidx.iloc[0]), g.row.tolist(), g.id.tolist(), g.speaker_id.tolist())
              for name, g in cand.groupby("shard", sort=True)]
    if a.limit_shards:
        groups = groups[: a.limit_shards]
    print(f"{len(cand)} candidates in {len(groups)} shards, {a.workers} workers", flush=True)

    done = total = failed = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(do_shard, *g, out_dir, shard_dir, a.keep_shards, a.target_db): g[1] for g in groups}
        for fut in as_completed(futs):
            done += 1
            try:
                sidx, n, state = fut.result()
                total += n
            except Exception as e:  # keep going, report at the end
                failed += 1
                print(f"shard {futs[fut]:03d} FAILED: {type(e).__name__}: {e}", flush=True)
                continue
            if done % 10 == 0 or done == len(groups):
                print(f"{done}/{len(groups)} shards, {total} utterances written", flush=True)

    parts = sorted((out_dir / "metrics").glob("*.parquet"))
    m = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    m.to_parquet(out_dir / "metrics.parquet", index=False)
    print(f"metrics for {len(m)} utterances ({m.out_dur.sum() / 3600:.1f} h) -> {out_dir / 'metrics.parquet'}; {failed} shards failed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
