#!/usr/bin/env python
"""Original clips against their restored versions (scripts/restore_audio.py), per reader.

Joins the measurements and the predicted naturalness of both versions for every clip that
has been restored and scored, and prints one row per reader: UTMOS, noise floor, the
floor-to-speech estimate and the share of energy above 5 kHz, before and after.

--wer N also transcribes N clips per reader in both versions with faster-whisper and
scores them against the book text and against each other. A restoration model rebuilds
the waveform from learned features, so it can change a sound; the word error rate against
the text must not rise, and the two transcripts should agree.

--samples N copies N pairs per reader to reports/restore/samples for listening.

    python scripts/score_utmos.py --wav wav-sidon --metrics metrics_sidon.parquet --out utmos_sidon.parquet
    python scripts/compare_restored.py --wer 100 --samples 6
"""
import argparse
import json
import pathlib
import shutil

import pandas as pd

from common import DATA, REPORTS


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--curation", default=str(DATA / "curation"))
    ap.add_argument("--wav", default="wav-sidon")
    ap.add_argument("--metrics", default="metrics_sidon.parquet")
    ap.add_argument("--utmos", default="utmos_sidon.parquet")
    ap.add_argument("--wer", type=int, default=0, help="clips per reader to transcribe in both versions")
    ap.add_argument("--samples", type=int, default=0, help="pairs per reader to copy for listening")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default="restore")
    a = ap.parse_args()

    cur = pathlib.Path(a.curation)
    cand = pd.read_parquet(cur / "candidates.parquet")[["id", "speaker_id", "text"]]
    before = pd.read_parquet(cur / "metrics.parquet").merge(pd.read_parquet(cur / "utmos.parquet"), on="id")
    after = pd.read_parquet(cur / a.metrics).merge(pd.read_parquet(cur / a.utmos), on="id")
    df = cand.merge(before, on="id").merge(after, on="id", suffixes=("", "_r"))
    df["gain"] = df.utmos_r - df.utmos
    print(f"{len(df)} clips with both versions\n")

    cols = ["utmos", "noise_db", "snr_db", "hf_db", "lead_s"]
    rows = []
    for spk, g in df.groupby("speaker_id"):
        r = dict(reader=int(spk), clips=len(g))
        for c in cols:
            r[c] = round(float(g[c].mean()), 2)
            r[c + "_restored"] = round(float(g[c + "_r"].mean()), 2)
        r["utmos_gain_p10"] = round(float(g.gain.quantile(0.10)), 2)
        r["share_worse"] = round(float((g.gain < 0).mean()), 3)
        r["restored_at_3.5_or_more"] = round(float((g.utmos_r >= 3.5).mean()), 3)
        r["original_at_3.5_or_more"] = round(float((g.utmos >= 3.5).mean()), 3)
        rows.append(r)
    table = pd.DataFrame(rows)
    print(table.T.to_string(header=False))
    out = REPORTS / a.out
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(per_reader=rows)

    if a.wer:
        import jiwer
        from faster_whisper import WhisperModel

        from eval_wer import NORM, norm_text, transcribe

        model = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=a.threads)
        wer = lambda refs, hyps: round(jiwer.wer(refs, hyps, reference_transform=NORM, hypothesis_transform=NORM), 4)
        summary["wer"] = []
        for spk, g in df.groupby("speaker_id"):
            g = g.sample(n=min(a.wer, len(g)), random_state=0)
            refs = [norm_text(t) for t in g.text]
            h0 = [transcribe(model, cur / "wav" / str(spk) / f"{i}.wav") for i in g.id]
            h1 = [transcribe(model, cur / a.wav / str(spk) / f"{i}.wav") for i in g.id]
            keep = [k for k, h in enumerate(h0) if h.strip()]
            r = dict(reader=int(spk), clips=len(g), wer_original=wer(refs, h0), wer_restored=wer(refs, h1),
                     wer_between=wer([h0[k] for k in keep], [h1[k] for k in keep]))
            summary["wer"].append(r)
            print(r, flush=True)
            json.dump([dict(id=i, text=t, original=x, restored=y) for i, t, x, y in zip(g.id, refs, h0, h1)],
                      open(out / f"transcripts_{spk}.json", "w"), ensure_ascii=False, indent=1)

    if a.samples:
        d = out / "samples"
        d.mkdir(exist_ok=True)
        for spk, g in df.groupby("speaker_id"):
            # spread over the original scores: worst, middle and best recordings of the reader
            g = g.sort_values("utmos")
            pick = g.iloc[:: max(1, len(g) // a.samples)].head(a.samples)
            for r in pick.itertuples():
                shutil.copy(cur / "wav" / str(spk) / f"{r.id}.wav", d / f"{spk}_{r.id}_a_original_{r.utmos:.2f}.wav")
                shutil.copy(cur / a.wav / str(spk) / f"{r.id}.wav", d / f"{spk}_{r.id}_b_restored_{r.utmos_r:.2f}.wav")
        print("listening pairs in", d)

    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
