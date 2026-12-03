#!/usr/bin/env python
"""Restore the candidate clips with Sidon and write them next to the originals.

Sidon (Nakata et al., arXiv 2509.17052, code and the v0.1 checkpoint under the MIT
licence, github.com/sarulab-speech/Sidon) is a speech restoration model made for cleaning
text-to-speech training data: a w2v-BERT 2.0 feature predictor followed by a vocoder. It
reads 16 kHz audio and writes 48 kHz audio without the noise, the room and the MP3
artefacts of the recording. The CML-TTS clips are LibriVox home recordings, and a voice
ends up at the quality of the clips it was trained on, so this is the cleaning step the
regulations allow when it is described.

For every clip in data/curation/metrics.parquet (or the clips of --set):
data/curation/wav/<speaker>/<id>.wav is restored, resampled to 22.05 kHz, cut to the
length of the original, levelled to the same speech level as the originals and written
to data/curation/wav-sidon/<speaker>/<id>.wav. The same measurements as
scripts/extract_audio.py are taken on the result and kept in
data/curation/metrics_sidon.parquet, so the two versions can be compared clip by clip.

Clips go through the model one at a time: the feature predictor has no padding mask, so
a padded batch would change the result. --part I/N takes every Nth clip, to split the
work over several GPUs. Finished clips are skipped, so a stopped run can be restarted.

    python scripts/restore_audio.py --limit 300                 # a sample, to measure first
    python scripts/restore_audio.py --part 0/2 & python scripts/restore_audio.py --part 1/2
    python scripts/score_utmos.py --wav wav-sidon --out utmos_sidon.parquet
"""
import argparse
import pathlib
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset

from common import DATA
from extract_audio import SR, measure

REPO = "sarulab-speech/sidon-v0.1"
MODEL_SR = 16_000      # what the feature predictor reads
OUT_SR = 48_000        # what the vocoder writes
TAIL = 24_000          # samples of silence the demo adds at 16 kHz so the last frame is complete


class Clips(Dataset):
    """Reads a clip and turns it into w2v-BERT input features on a worker process."""

    def __init__(self, rows, src):
        self.rows, self.src, self.pre = rows, src, None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import transformers

        if self.pre is None:
            self.pre = transformers.SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
        uid, spk = self.rows[i]
        y, sr = sf.read(str(self.src / spk / f"{uid}.wav"), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        w = torch.from_numpy(0.9 * y / max(float(np.abs(y).max()), 1e-6)).view(1, -1)
        w = torchaudio.functional.highpass_biquad(w, sr, 50)
        w = torchaudio.functional.resample(w, sr, MODEL_SR).view(-1)
        w = torch.nn.functional.pad(w, (160, TAIL + 160))
        feats = self.pre(w.numpy(), sampling_rate=MODEL_SR, return_tensors="pt")["input_features"]
        return uid, spk, feats, len(y), sr


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--curation", default=str(DATA / "curation"))
    ap.add_argument("--set", help="only the clips of data/piper/SET/metadata.csv")
    ap.add_argument("--limit", type=int, help="an evenly spread sample of this many clips per reader")
    ap.add_argument("--part", default="0/1", help="I/N: every Nth clip starting at I")
    ap.add_argument("--target-db", type=float, default=-20.0, help="speech level of the output, dBFS")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="wav-sidon")
    a = ap.parse_args()

    cur = pathlib.Path(a.curation)
    src, dst = cur / "wav", cur / a.out
    m = pd.read_parquet(cur / "metrics.parquet")[["id"]]
    m["spk"] = m.id.str.split("_").str[0]
    if a.set:
        lines = (DATA / "piper" / a.set / "metadata.csv").read_text(encoding="utf-8").splitlines()
        keep = {pathlib.Path(l.split("|", 1)[0]).stem for l in lines if l.strip()}
        m = m[m.id.isin(keep)]
    m = m.sort_values("id")
    if a.limit:
        m = pd.concat([g.iloc[:: max(1, len(g) // a.limit)].head(a.limit) for _, g in m.groupby("spk")])
    i, n = (int(x) for x in a.part.split("/"))
    m = m.iloc[i::n]
    rows = [(u, s) for u, s in zip(m.id, m.spk) if not (dst / s / f"{u}.wav").exists()]
    print(f"{len(rows)} clips to restore, {len(m) - len(rows)} already there, part {a.part}", flush=True)
    if not rows:
        return

    from huggingface_hub import hf_hub_download

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kind = "cuda" if dev == "cuda" else "cpu"
    fe = torch.jit.load(hf_hub_download(REPO, f"feature_extractor_{kind}.pt"), map_location=dev).to(dev).eval()
    dec = torch.jit.load(hf_hub_download(REPO, f"decoder_{kind}.pt"), map_location=dev).to(dev).eval()
    down = torchaudio.transforms.Resample(OUT_SR, SR, lowpass_filter_width=64, rolloff=0.95).to(dev)

    # One table per part, kept across restarts and replaced in one step, so that parts
    # running side by side never write the same file. The table of all parts is rebuilt
    # from them at the end of every run.
    part = cur / f"metrics_sidon.part{i}of{n}.parquet"
    recs = pd.read_parquet(part).to_dict("records") if part.exists() else []

    def save():
        tmp = part.with_suffix(".tmp")
        pd.DataFrame(recs).to_parquet(tmp, index=False)
        tmp.replace(part)

    dl = DataLoader(Clips(rows, src), batch_size=None, num_workers=a.workers, shuffle=False)
    t0, audio = time.time(), 0.0
    with torch.inference_mode():
        for k, (uid, spk, feats, n_in, sr) in enumerate(dl, 1):
            h = fe(feats.to(dev))["last_hidden_state"]
            y48 = dec(h.transpose(1, 2)).view(-1)
            y = down(y48.view(1, -1)).view(-1).float().cpu().numpy()
            want = int(round(n_in * SR / sr))
            y = y[:want] if len(y) >= want else np.pad(y, (0, want - len(y)))
            s = measure(y, SR)
            gain = 10 ** ((a.target_db - s["speech_db"]) / 20)
            gain = min(gain, 0.97 / max(s["peak"], 1e-6))
            d = dst / spk
            d.mkdir(parents=True, exist_ok=True)
            sf.write(str(d / f"{uid}.wav"), np.clip(y * gain, -1.0, 1.0), SR, subtype="PCM_16")
            recs.append(dict(id=uid, gain_db=float(20 * np.log10(gain)), **s))
            audio += want / SR
            if k % 500 == 0 or k == len(rows):
                el = time.time() - t0
                print(f"{k}/{len(rows)}  {audio / 3600:.2f} h of audio in {el / 60:.1f} min "
                      f"({audio / el:.0f} times real time)", flush=True)
                save()

    parts = [pd.read_parquet(f) for f in sorted(cur.glob("metrics_sidon.part*of*.parquet"))]
    allm = pd.concat(parts, ignore_index=True).drop_duplicates("id", keep="last")
    tmp = cur / "metrics_sidon.tmp"
    allm.to_parquet(tmp, index=False)
    tmp.replace(cur / "metrics_sidon.parquet")
    print(f"{len(allm)} restored clips measured -> {cur / 'metrics_sidon.parquet'}", flush=True)


if __name__ == "__main__":
    main()
