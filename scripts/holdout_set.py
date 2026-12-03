#!/usr/bin/env python
"""Set aside clips of one reader as a test set: her own reading of sentences no model sees.

The organisers evaluate speaker 496. The 200 test sentences of the corpus are read by
other people, so they say how a voice compares with readers in general, not with her. A
voice of hers is best measured against her: the same sentences, her recording next to the
synthesis, for speaking time, pauses, pitch movement and how well the sounds fit the text
(scripts/eval_listening.py --baseline), and for what a recogniser makes of both
(scripts/eval_wer.py --from).

Takes --n clips whose book text and recogniser transcripts agree closely (source "book"
in the table of scripts/repair_text.py, phoneme error at most --max-per), between 3 and
12 seconds, evenly spread over the reader's clips in corpus order. Writes

    data/eval/NAME/0000.wav ...     the clips (restored version by default)
    data/eval/NAME/transcripts.json their texts, in the layout scripts/eval_wer.py writes
    data/eval/NAME/ids.txt          the clip ids, for scripts/build_trainset.py --exclude

    python scripts/holdout_set.py --speaker 496 --n 100 --name spk496-test
"""
import argparse
import json
import pathlib
import shutil

import numpy as np
import pandas as pd

from common import DATA


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--speaker", type=int, required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--name", required=True)
    ap.add_argument("--version", default="sidon")
    ap.add_argument("--max-per", type=float, default=0.02)
    ap.add_argument("--curation", default=str(DATA / "curation"))
    a = ap.parse_args()

    cur = pathlib.Path(a.curation)
    sfx = f"_{a.version}" if a.version else ""
    fix = pd.read_parquet(cur / f"text_repair{sfx}.parquet")
    met = pd.read_parquet(cur / f"metrics{sfx}.parquet")[["id", "out_dur", "lead_s", "trail_s"]]
    df = fix[(fix.speaker_id == a.speaker) & (fix.source == "book") & (fix.per_book <= a.max_per)].merge(met, on="id")
    df = df[df.out_dur.between(3.0, 12.0) & (df.lead_s <= 1.0) & (df.trail_s <= 1.0)].sort_values("id")
    if len(df) < a.n:
        raise SystemExit(f"only {len(df)} clips qualify, {a.n} asked")
    pick = df.iloc[np.linspace(0, len(df) - 1, a.n).round().astype(int)]

    out = DATA / "eval" / a.name
    out.mkdir(parents=True, exist_ok=True)
    wav = cur / (f"wav-{a.version}" if a.version else "wav") / str(a.speaker)
    for i, r in enumerate(pick.itertuples()):
        shutil.copyfile(wav / f"{r.id}.wav", out / f"{i:04d}.wav")
    json.dump([dict(ref=t, hyp="") for t in pick.train_text], open(out / "transcripts.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    (out / "ids.txt").write_text("\n".join(pick.id) + "\n", encoding="utf-8")
    print(f"{len(pick)} clips of reader {a.speaker}, {pick.out_dur.sum() / 60:.1f} min, from {len(df)} that qualify -> {out}")


if __name__ == "__main__":
    main()
