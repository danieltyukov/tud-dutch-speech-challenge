#!/usr/bin/env python
"""Audio quality of folders of wavs with two predictors that rate the signal, not the voice.

UTMOS22 (scripts/eval_mos.py) predicts naturalness as one number. The listening test
of the challenge rates audio quality separately, so this script adds two public
predictors that split quality into parts:

  DNSMOS P.835 (Microsoft)  SIG  speech signal, BAK  background noise, OVRL  overall,
                            and the older P.808 score. 1 to 5, higher is better.
  NISQA v2 (TU Berlin)      MOS and four dimensions: noisiness, coloration,
                            discontinuity, loudness. 1 to 5, higher is better.

Both come with torchmetrics and fetch their weights on first use (to ~/.torchmetrics), so
the first run needs internet. Neither was trained on Dutch; use them to compare versions
of the same speech (a clip and its restored copy, two voices on the same sentences), not
as absolute numbers.

    python scripts/eval_quality.py reports/wer200/reference reports/wer200/nl_NL-pim-medium
    python scripts/eval_quality.py data/curation/wav-sidon/1724 --limit 200
    python scripts/eval_quality.py data/curation/wav/1724 --like data/curation/wav-sidon/1724 --limit 200

--like DIR scores only the files that also exist in DIR, so that an original folder and a
folder with a sample of restored clips are compared on the same clips. Writes
reports/quality.json (--out) and keeps the rows of earlier calls.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from common import REPORTS

DNS = ["dnsmos_p808", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"]
NIS = ["nisqa_mos", "nisqa_noisiness", "nisqa_discontinuity", "nisqa_coloration", "nisqa_loudness"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--like", help="score only files that also exist in this folder")
    ap.add_argument("--limit", type=int, help="at most this many files per folder, evenly spread")
    ap.add_argument("--out", default="quality.json", help="file name under reports/")
    ap.add_argument("--no-nisqa", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score as dnsmos
    if not a.no_nisqa:
        from torchmetrics.functional.audio.nisqa import non_intrusive_speech_quality_assessment as nisqa

    out_path = REPORTS / a.out
    res = json.load(open(out_path)) if out_path.exists() else {}
    for folder in a.folders:
        d = Path(folder)
        files = sorted(d.glob("*.wav"))
        if a.like:
            names = {p.name for p in Path(a.like).glob("*.wav")}
            files = [p for p in files if p.name in names]
        if a.limit and len(files) > a.limit:
            files = files[:: len(files) // a.limit][: a.limit]
        rows = []
        for k, p in enumerate(files, 1):
            y, sr = sf.read(str(p), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            # DNSMOS works at 16 kHz and NISQA at 48 kHz; both resample inside, given the true rate
            x = torch.from_numpy(y)
            r = dict(zip(DNS, dnsmos(x, sr, personalized=False, num_threads=a.threads).reshape(-1).tolist()))
            if not a.no_nisqa:
                r.update(zip(NIS, nisqa(x, sr).reshape(-1).tolist()))
            rows.append(r)
            if k % 50 == 0:
                print(f"{d}: {k}/{len(files)}", flush=True)
        if not rows:
            print(f"{d}: no wavs")
            continue
        keys = list(rows[0])
        res[str(d)] = dict(n=len(rows), **{k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys})
        print(str(d), json.dumps(res[str(d)]), flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out_path, "w"), indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
