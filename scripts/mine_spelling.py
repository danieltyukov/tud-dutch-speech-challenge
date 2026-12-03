#!/usr/bin/env python
"""Find old spellings that espeak-ng reads differently from what the readers say.

scripts/textnorm_nl.py holds a few targeted spelling rules. This script looks for the
ones that are still missing, from the data: every transcribed clip gives pairs of
(word in the training text, word the recogniser wrote in its place). A pair is a
candidate rule when it occurs often, when the recogniser writes the other word most of
the times the text word occurs, and when espeak-ng gives the two words different
phonemes. Same-sounding spellings (zoo and zo) drop out by the last condition, one-off
recognition errors by the first two.

Whisper transcripts of the restored clips are the best evidence (modern spelling, low
error rate): data/curation/asr_sidon.parquet and its parts, from
scripts/transcribe_clips.py --version sidon. --wav2vec uses the transcripts that come
with the corpus instead, which exist for every clip and are more literal.

The output is a list to read, not a rule set: Whisper also modernises grammar ("den" to
"de") where the reader may well say the old form, so every row needs a look, and a
listen where it matters, before it becomes a rule.

    python scripts/mine_spelling.py --min-count 8 --out reports/spelling_candidates.csv
"""
import argparse
import collections
import csv
import difflib
import pathlib
import re

import pandas as pd

from common import DATA, REPORTS
from textnorm_nl import CASE_PAIRS, _WORD, apply_asr_evidence, modernise


def tokens(s):
    return re.sub(r"[^\w\s']", " ", str(s).lower()).split()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--curation", default=str(DATA / "curation"))
    ap.add_argument("--version", default="sidon", help="transcripts of this version of the clips")
    ap.add_argument("--wav2vec", action="store_true", help="use the corpus transcripts of all clips instead")
    ap.add_argument("--max-per", type=float, default=0.15, help="skip clips whose transcript is further than this from the text")
    ap.add_argument("--min-count", type=int, default=8)
    ap.add_argument("--min-share", type=float, default=0.3, help="share of the text word's occurrences heard as the other word")
    ap.add_argument("--out", default="spelling_candidates.csv", help="file name under reports/")
    a = ap.parse_args()

    cur = pathlib.Path(a.curation)
    cand = pd.read_parquet(cur / "candidates.parquet")[["id", "speaker_id", "text", "transcript_wav2vec"]]
    if a.wav2vec:
        df = cand.assign(heard=cand.transcript_wav2vec)
    else:
        sfx = f"_{a.version}" if a.version else ""
        tables = [cur / f"asr{sfx}.parquet"] + sorted(cur.glob(f"asr{sfx}.part*.parquet"))
        asr = pd.concat([pd.read_parquet(f) for f in tables if f.exists()], ignore_index=True).drop_duplicates("id")
        asr = asr[asr.per <= a.max_per]
        df = cand.merge(asr[["id", "transcript"]], on="id").rename(columns={"transcript": "heard"})
    print(f"{len(df)} clips", flush=True)

    pairs, totals, readers = collections.Counter(), collections.Counter(), collections.defaultdict(set)
    for r in df.itertuples():
        # the text as it is trained on today, so that only what the rules miss shows up
        text = modernise(apply_asr_evidence(r.text, r.transcript_wav2vec)[0])
        tw, hw = [w.lower() for w in _WORD.findall(text)], tokens(r.heard)
        totals.update(tw)
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=tw, b=hw, autojunk=False).get_opcodes():
            if op == "replace" and i2 - i1 == j2 - j1:
                for k in range(i2 - i1):
                    pairs[(tw[i1 + k], hw[j1 + k])] += 1
                    readers[(tw[i1 + k], hw[j1 + k])].add(r.speaker_id)

    from piper.phonemize_espeak import EspeakPhonemizer
    esp = EspeakPhonemizer()
    drop = str.maketrans("", "", "ˈˌ ")
    ph = lambda w: "".join("".join(s) for s in esp.phonemize("nl", w)).translate(drop)

    rows = []
    for (t, h), n in pairs.most_common():
        if n < a.min_count:
            break
        share = n / totals[t]
        if share < a.min_share:
            continue
        pt, phh = ph(t), ph(h)
        if pt == phh:
            continue
        rows.append(dict(text_word=t, heard_word=h, count=n, occurrences=totals[t], share=round(share, 3),
                         readers=len(readers[(t, h)]), espeak_text=pt, espeak_heard=phh,
                         case_pair=int(h in CASE_PAIRS.get(t, ()))))
    out = REPORTS / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["text_word"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} candidate pairs -> {out}")
    for r in rows[:60]:
        print(f"{r['text_word']:18s} {r['heard_word']:16s} {r['count']:5d} of {r['occurrences']:5d} ({r['share']:.2f})  "
              f"readers {r['readers']}  {r['espeak_text']} | {r['espeak_heard']}{'  case pair' if r['case_pair'] else ''}")


if __name__ == "__main__":
    main()
