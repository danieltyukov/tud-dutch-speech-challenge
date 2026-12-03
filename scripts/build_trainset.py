"""Choose the training utterances and write the Piper CSV.

Joins the candidate list with the audio measurements (extract_audio.py) and the predicted
naturalness (score_utmos.py), drops utterances with audible defects, ranks the rest by a
quality score and keeps the best --hours per speaker. The text is modernised
(textnorm_nl.py) and written as `<speaker>/<id>.wav|text` (one speaker) or
`<speaker>/<id>.wav|<speaker>|text` (several), relative to data/curation/wav.

Quality score: z(UTMOS) + 0.5 z(floor-to-speech SNR), z-scored within the speaker, so a
reader is ranked against their own recordings and not against a studio voice.

    python scripts/build_trainset.py --name s2450-40h --speakers 2450 --hours 40
    python scripts/build_trainset.py --name s1724-3h-edge --speakers 1724 --hours 3 --min-utmos 2.6 --edge-words
    python scripts/build_trainset.py --name m3-edge --speakers 1724 1666 2450 --hours 8 3 8 --edge-words
    python scripts/build_trainset.py --name r1724-8h-edge --speakers 1724 --hours 8 --edge-words --version sidon

--hours takes one value for all readers or one per reader, in the order of --speakers.
--version NAME ranks and filters on the measurements and scores of another version of
the clips (metrics_NAME.parquet and utmos_NAME.parquet, for example the restored clips of
scripts/restore_audio.py); train on that version with AUDIO_DIR=data/curation/wav-NAME.
--balance-duration ranks the UTMOS score within five duration classes of the reader: the
score falls with the length of a clip, and without this the best hours are short phrases.
--max-per keeps a clip only if its Whisper transcript (scripts/transcribe_clips.py, same
version) is within that phoneme error rate of the training text: what the recogniser
hears has to be what the voice is told the clip says.

--repair uses the corrected texts of scripts/repair_text.py for the readers that have
them (speaker 496): a clip is kept if that script gave it a text, and trained on that text.

--edge-words keeps a clip only if the first and the last word of its text are also the
first and the last word the recogniser heard. In about one clip in ten the cut between two
clips fell inside the sentence: the audio starts after the first word, or the text starts
in the middle of one ("k voel me" for a clip that says "ik voel me"). Voices trained with
those clips drop or garble the first word of a sentence (scripts/analyze_wer.py).
"""
import argparse
import difflib
import json
import pathlib
import re
import string

import numpy as np
import pandas as pd

from common import DATA
from textnorm_nl import apply_asr_evidence, modernise


_PUNCT = str.maketrans("", "", string.punctuation + "„”“’‘…«»")


def _words(text):
    return re.sub(r"\s+", " ", str(text).lower().translate(_PUNCT)).strip().split()


def _same(a, b, floor=0.75):
    """One word in old spelling and as the recogniser wrote it: menschen and mensen, den and de."""
    return a == b or difflib.SequenceMatcher(a=a, b=b).ratio() >= floor


def _edge(t, h, tail=False):
    """The first (or, with tail, the last) word of t against that end of h, allowing one of
    them to be written as two."""
    if tail:
        t, h = t[::-1], h[::-1]
    join = (lambda a, b: b + a) if tail else (lambda a, b: a + b)
    if _same(t[0], h[0]):
        return True
    if len(h) > 1 and _same(t[0], join(h[0], h[1]), 0.9):      # overeindspringend, heard as two words
        return True
    return len(t) > 1 and _same(join(t[0], t[1]), h[0], 0.9)    # van daar, heard as vandaar


def edge_words_match(text, heard):
    """True if the text and the recogniser's transcript start and end with the same word."""
    t, h = _words(text), _words(heard)
    if not t or not h:
        return False
    return _edge(t, h) and _edge(t, h, tail=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--speakers", nargs="+", type=int, required=True)
    ap.add_argument("--hours", type=float, nargs="+", default=[40.0],
                    help="hours to keep per speaker: one value, or one per speaker")
    ap.add_argument("--max-per", type=float, default=None,
                    help="drop clips whose Whisper transcript (scripts/transcribe_clips.py) is further than this "
                         "phoneme error rate from the training text; clips that were not transcribed are dropped too")
    ap.add_argument("--max-cer", type=float, default=None,
                    help="the same on the character error rate against the book text")
    ap.add_argument("--balance-duration", action="store_true",
                    help="rank the UTMOS score within five duration classes per speaker, so the set keeps the "
                         "reader's mix of short and long clips")
    ap.add_argument("--version", default=None,
                    help="rank on metrics_VERSION.parquet and utmos_VERSION.parquet instead of the originals")
    ap.add_argument("--min-lev", type=float, default=0.95)
    ap.add_argument("--min-utmos", type=float, default=None)
    ap.add_argument("--max-clip", type=float, default=1e-4)
    ap.add_argument("--max-edge-silence", type=float, default=1.5)
    ap.add_argument("--snr-floor-quantile", type=float, default=0.10, help="drop the noisiest share per speaker")
    ap.add_argument("--no-textnorm", action="store_true")
    ap.add_argument("--edge-words", action="store_true",
                    help="drop clips whose first or last word the recogniser did not hear")
    ap.add_argument("--repair", action="store_true",
                    help="for the readers in text_repair_VERSION.parquet (scripts/repair_text.py): keep the clips it "
                         "gave a text and train on that text; its checks replace --min-lev, --max-per and --edge-words for them")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="files with clip ids to leave out, one per line (the test clips of scripts/holdout_set.py)")
    ap.add_argument("--curation", default=str(DATA / "curation"))
    a = ap.parse_args()

    if len(a.hours) not in (1, len(a.speakers)):
        ap.error("--hours takes one value or one per speaker")
    hours = dict(zip(a.speakers, a.hours if len(a.hours) > 1 else a.hours * len(a.speakers)))
    suffix = f"_{a.version}" if a.version else ""

    cur = pathlib.Path(a.curation)
    df = pd.read_parquet(cur / "candidates.parquet").merge(pd.read_parquet(cur / f"metrics{suffix}.parquet"), on="id")
    df = df.merge(pd.read_parquet(cur / f"utmos{suffix}.parquet"), on="id")
    df = df[df.speaker_id.isin(a.speakers)].copy()
    held_out = {i for f in a.exclude for i in pathlib.Path(f).read_text(encoding="utf-8").split()}
    df = df[~df.id.isin(held_out)].copy()
    if a.max_cer is not None or a.max_per is not None:
        tables = [cur / f"asr{suffix}.parquet"] + sorted(cur.glob(f"asr{suffix}.part*.parquet"))
        asr = pd.concat([pd.read_parquet(f)[["id", "cer", "per"]] for f in tables if f.exists()], ignore_index=True)
        df = df.merge(asr.drop_duplicates("id"), on="id", how="left")
    n0, h0 = len(df), df.out_dur.sum() / 3600

    snr_lo = df.groupby("speaker_id").snr_db.transform(lambda s: s.quantile(a.snr_floor_quantile))
    ok = (df.clip_frac <= a.max_clip) & (df.snr_db >= snr_lo)
    ok &= (df.lead_s <= a.max_edge_silence) & (df.trail_s <= a.max_edge_silence)
    if a.min_utmos is not None:
        ok &= df.utmos >= a.min_utmos
    # does the text say what the clip says
    text_ok = df.levenshtein >= a.min_lev
    if a.max_cer is not None:
        text_ok &= df.cer <= a.max_cer          # no transcript: not kept
    if a.max_per is not None:
        text_ok &= df.per <= a.max_per
    if a.edge_words:
        text_ok &= pd.Series([edge_words_match(t, h) for t, h in zip(df.text, df.transcript_wav2vec)], index=df.index)
    df["repaired_text"] = None
    if a.repair:
        fix = pd.read_parquet(cur / f"text_repair{suffix}.parquet")
        df = df.drop(columns="repaired_text").merge(
            fix[["id", "source", "train_text"]].rename(columns={"train_text": "repaired_text"}), on="id", how="left")
        repaired = df.speaker_id.isin(set(fix.speaker_id))
        text_ok = text_ok.where(~repaired.values, (df.repaired_text.notna() & (df.source != "dropped")).values)
    ok = pd.Series(ok.values & text_ok.values, index=df.index)
    df = df[ok].copy()

    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    if a.balance_duration:
        # UTMOS falls with the length of a clip (correlation -0.3 for both main readers), so
        # the best hours by the plain score are short phrases. Scored within its duration
        # class, a long clip competes with long clips only.
        cls = df.groupby("speaker_id").out_dur.transform(lambda d: pd.qcut(d, 5, labels=False, duplicates="drop"))
        utmos_z = df.groupby(["speaker_id", cls]).utmos.transform(z)
    else:
        utmos_z = df.groupby("speaker_id").utmos.transform(z)
    df["quality"] = utmos_z + 0.5 * df.groupby("speaker_id").snr_db.transform(z)
    df = df.sort_values(["speaker_id", "quality"], ascending=[True, False])
    df["cum_h"] = df.groupby("speaker_id").out_dur.cumsum() / 3600
    sel = df[df.cum_h <= df.speaker_id.map(hours)].copy()

    fixes = 0
    if a.no_textnorm:
        sel["train_text"] = sel.text
    else:
        texts = []
        for t, asr, fixed in zip(sel.text, sel.transcript_wav2vec, sel.repaired_text):
            if isinstance(fixed, str) and fixed:
                texts.append(modernise(fixed))      # the text scripts/repair_text.py settled on
                continue
            t2, k = apply_asr_evidence(t, asr)
            fixes += k
            texts.append(modernise(t2))
        sel["train_text"] = texts
    sel["train_text"] = sel.train_text.str.replace("|", " ", regex=False).str.replace(r"\s+", " ", regex=True).str.strip()

    out = DATA / "piper" / a.name
    out.mkdir(parents=True, exist_ok=True)
    sel = sel.sample(frac=1.0, random_state=0)  # Piper takes the validation split off the end of the file
    multi = len(a.speakers) > 1
    if multi:
        # Piper numbers the speakers in the order they first appear in the file. One clip of
        # each reader goes to the top, in the order of --speakers, so the first reader named
        # is speaker 0: the voice every tool synthesises when no speaker is given.
        lead = [sel.index[sel.speaker_id == s][0] for s in a.speakers]
        sel = pd.concat([sel.loc[lead], sel.drop(index=lead)])
    with open(out / "metadata.csv", "w", encoding="utf-8") as f:
        for r in sel.itertuples():
            rel = f"{r.speaker_id}/{r.id}.wav"
            f.write(f"{rel}|{r.speaker_id}|{r.train_text}\n" if multi else f"{rel}|{r.train_text}\n")
    sel.drop(columns=["cum_h"]).to_parquet(out / "selection.parquet", index=False)

    per = sel.groupby("speaker_id").agg(
        utts=("id", "size"), hours=("out_dur", lambda d: round(d.sum() / 3600, 2)),
        utmos=("utmos", "mean"), snr_db=("snr_db", "mean"), lev=("levenshtein", "mean"), wps=("wps", "median"))
    stats = dict(
        name=a.name, speakers=a.speakers, candidates=n0, candidate_hours=round(h0, 1),
        after_filters=int(ok.sum()), selected=len(sel), selected_hours=round(sel.out_dur.sum() / 3600, 2),
        text_changed=int((sel.train_text != sel.text).sum()), case_fixes_from_asr=fixes,
        utmos_cut=round(float(sel.utmos.min()), 3), args=vars(a),
        per_speaker=json.loads(per.round(3).to_json(orient="index")),
    )
    json.dump(stats, open(out / "stats.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "args"}, indent=1))
    print("wrote", out / "metadata.csv")


if __name__ == "__main__":
    main()
