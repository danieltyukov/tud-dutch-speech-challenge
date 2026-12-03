"""Predicted naturalness (UTMOS22 strong) for every extracted candidate wav, on GPU.

Same predictor as scripts/eval_mos.py and as piper.train's val_mos, so the curation
scores, the training curves and the evaluation table share one scale.

The predictor has no padding mask, so padding a batch would change the scores. Instead
the clips are sorted by length and each batch is cut to its shortest clip; neighbours in
that order differ by a few milliseconds, so almost nothing is cut. --batch 1 scores every
clip whole. --recheck N rescores N clips that already have a score and prints the
difference, to confirm the batched scores match the one-by-one ones.

Writes data/curation/utmos.parquet and appends when rerun (scored ids are skipped).
--wav, --metrics and --out score another version of the clips, for example the restored
ones of scripts/restore_audio.py.

    python scripts/score_utmos.py --batch 32
    python scripts/score_utmos.py --wav wav-sidon --metrics metrics_sidon.parquet --out utmos_sidon.parquet
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from common import DATA


class Batches(Dataset):
    def __init__(self, groups):
        self.groups = groups

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        ids, paths = self.groups[i]
        ys, sr = [], None
        for p in paths:
            y, sr = sf.read(p, dtype="float32")
            ys.append(y)
        n = min(len(y) for y in ys)
        return ids, torch.from_numpy(np.stack([y[:n] for y in ys])), sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curation", default=str(DATA / "curation"))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--recheck", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--wav", default="wav", help="folder of the clips under the curation folder")
    ap.add_argument("--metrics", default="metrics.parquet", help="table with the id and out_dur of the clips to score")
    ap.add_argument("--out", default="utmos.parquet")
    a = ap.parse_args()

    cur = pathlib.Path(a.curation)
    out = cur / a.out
    have = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["id", "utmos"])
    seen = dict(zip(have.id, have.utmos))
    m = pd.read_parquet(cur / a.metrics)[["id", "out_dur"]].sort_values("out_dur")
    m["spk"] = m.id.str.split("_").str[0]
    if a.recheck:
        m = m[m.id.isin(seen)].iloc[:: max(1, int(m.id.isin(seen).sum() / a.recheck))]
    else:
        m = m[~m.id.isin(seen)]
    if a.limit:
        m = m.iloc[: a.limit]
    ids = m.id.tolist()
    paths = [cur / a.wav / s / f"{i}.wav" for s, i in zip(m.spk, m.id)]
    groups = [(ids[k:k + a.batch], paths[k:k + a.batch]) for k in range(0, len(ids), a.batch)]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{len(ids)} wavs in {len(groups)} batches on {dev} ({len(seen)} already scored)", flush=True)

    model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval().to(dev)
    dl = DataLoader(Batches(groups), batch_size=None, num_workers=a.workers, shuffle=False)
    rows = []
    with torch.inference_mode():
        for k, (bids, y, sr) in enumerate(dl, 1):
            s = model(y.to(dev), int(sr)).reshape(-1).float().cpu().tolist()
            rows += list(zip(bids, s))
            if k % 200 == 0:
                print(f"{len(rows)}/{len(ids)}", flush=True)
                if not a.recheck:
                    pd.concat([have, pd.DataFrame(rows, columns=["id", "utmos"])], ignore_index=True).to_parquet(out, index=False)
    new = pd.DataFrame(rows, columns=["id", "utmos"])
    if a.recheck:
        d = new.utmos - new.id.map(seen)
        print(f"recheck of {len(new)} clips: mean abs difference {d.abs().mean():.4f}, max {d.abs().max():.4f}, "
              f"correlation {np.corrcoef(new.utmos, new.id.map(seen))[0, 1]:.5f}", flush=True)
        return
    res = pd.concat([have, new], ignore_index=True)
    res.to_parquet(out, index=False)
    print(f"{len(res)} scores -> {out}; mean {res.utmos.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
