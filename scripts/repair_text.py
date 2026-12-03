#!/usr/bin/env python
"""Give every clip of a reader a training text that is what the clip says, or drop it.

The corpus text of a clip is a stretch of the book that an aligner matched to the audio.
For the main readers it fits in most clips and the rest can be dropped. For a reader with
little audio that is too wasteful: of speaker 496's 9.4 hours only 4.4 have a corpus
transcript similarity of 0.9 or more, mostly because the cut in the audio fell a few words
away from the cut in the text. The clip then says "Eindelijk begonnen was met niet meer
naar mijn neef Pieter Stastok ..." and its text starts at "neef Pieter Stastok". This
script corrects such texts instead of dropping the clips, which the regulations allow when
it is described (section 2).

Three texts per clip, all for the version of the clip that is trained on:

  book     the corpus text after scripts/textnorm_nl.py
  whisper  faster-whisper large-v3-turbo (scripts/transcribe_clips.py): it hears every word
           of the clip, writes modern spelling and can misspell a name
  literal  a Dutch wav2vec 2.0 recogniser without a language model (the one of
           scripts/eval_listening.py), computed here: it cannot invent text

The book words are aligned with the whisper words, word by word, allowing either side to
stick out at both ends. The result is one of:

  book          the book text covers what whisper heard: kept as it is, with its punctuation
  book+heard    whisper heard words before or after the stretch the book text covers: they
                are put in front of or behind the book text
  book-trimmed  the book text has words before or after what was heard: they are cut
  whisper       the book text does not fit at all, and the two recognisers agree closely:
                the whisper transcript is the text
  dropped       nothing above holds, or a check fails

The checks, as phoneme error rates (espeak-ng on both sides, no stress marks): the final
text against whisper (--max-per), the final text against the literal recogniser
(--max-literal), and the first and last sounds of the final text against the literal
recogniser's, so that a clip cut inside a word does not get through. Clips with digits or
with words of the Maastricht dialect poems in speaker 496's recordings are dropped.

Writes data/curation/text_repair_VERSION.parquet (id, train_text, source and the error
rates), which scripts/build_trainset.py --repair reads.

    python scripts/repair_text.py --curation data/curation-496 --version sidon
"""
import argparse
import difflib
import functools
import pathlib
import re

import librosa
import numpy as np
import pandas as pd
import torch

from common import DATA
from eval_listening import LITERAL_MODEL, SR, Ctc, errors, letters, phonemes
from textnorm_nl import apply_asr_evidence, modernise

DIALECT = re.compile(r"\b(iech|diech|miech|neet|dao|häör|vaan|höbbe|euver|kump|geit|aonsteit|t'hoes|mestreech\w*)\b", re.I)
_TOKEN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*", re.UNICODE)


def tokens(text):
    """(word in lower case, start, end) for every word of a text."""
    return [(m.group(0).lower(), m.start(), m.end()) for m in _TOKEN.finditer(text)]


@functools.lru_cache(maxsize=200_000)
def similar(a, b):
    """One word as the book spells it and as a recogniser wrote it: menschen and mensen, den and de."""
    return a == b or difflib.SequenceMatcher(a=a, b=b).ratio() >= 0.75


def align(bw, ww):
    """Pairs (i, j) of matching words in the best alignment of two word lists.

    Either list may stick out at the start and at the end without cost (overlap
    alignment), so a text that begins three words late still aligns over its whole length.
    """
    n, m = len(bw), len(ww)
    score = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = score[i - 1, j - 1] + (2 if similar(bw[i - 1], ww[j - 1]) else -1)
            score[i, j] = max(d, score[i - 1, j] - 1, score[i, j - 1] - 1)
    # the best end is anywhere on the last row or the last column
    i, j = max([(n, j) for j in range(m + 1)] + [(i, m) for i in range(n + 1)], key=lambda p: score[p])
    pairs = []
    while i > 0 and j > 0:
        same = similar(bw[i - 1], ww[j - 1])
        if score[i, j] == score[i - 1, j - 1] + (2 if same else -1):
            if same:
                pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif score[i, j] == score[i - 1, j] - 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def per(a, b):
    """Phoneme error rate of text b against text a; 1.0 if either has no phonemes."""
    pa, pb = phonemes(a), phonemes(b)
    if not pa or not pb:
        return 1.0
    return float(errors(pa, pb))


def edges_agree(a, b, k=8, slack=3):
    """The first and the last k phonemes of two texts differ in at most `slack` places each."""
    pa, pb = phonemes(a), phonemes(b)
    if len(pa) < k or len(pb) < k:
        return False
    dist = lambda x, y: round(errors(x, y) * len(x))
    return dist(pa[:k], pb[:k]) <= slack and dist(pa[-k:], pb[-k:]) <= slack


def merge(book, whisper):
    """The training text built from the book text and what whisper heard, and how it was built.

    Returns (text, source) with source book, book+heard, book-trimmed or None when the book
    text does not align with the transcript.
    """
    bt, wt = tokens(book), tokens(whisper)
    bw, ww = [t[0] for t in bt], [t[0] for t in wt]
    if len(bw) < 2 or len(ww) < 2:
        return None, None
    pairs = align(bw, ww)
    if len(pairs) < max(2, 0.6 * min(len(bw), len(ww))):
        return None, None
    (i0, j0), (i1, j1) = pairs[0], pairs[-1]

    def claimed(book_words, heard_words, from_end):
        """How many of the heard words next to the aligned stretch are the unmatched book words.

        At an end where both sides have words left, the book words are either the same
        words as the nearest heard ones, written differently (a name, an old form), or
        they were not read. Returns the number of heard words they account for, 0 if they
        were not read.
        """
        if not book_words or not heard_words:
            return 0
        best, best_k = 1.0, 0
        for k in range(1, min(len(heard_words), len(book_words) + 3) + 1):
            part = heard_words[len(heard_words) - k:] if from_end else heard_words[:k]
            e = per(" ".join(book_words), " ".join(part))
            if e <= best:       # on a tie the longer stretch: the heard words are not said twice
                best, best_k = e, k
        return best_k if best <= 0.5 else 0

    heard, trimmed = False, False
    # the start: book words before the stretch, heard words before the stretch
    k = claimed(bw[:i0], ww[:j0], from_end=True)
    start, j_first = (0, j0 - k) if k else (i0, j0)
    trimmed |= start > 0
    prefix = whisper[: wt[j_first][1]].strip() if j_first > 0 else ""
    heard |= bool(prefix)
    # the end
    k = claimed(bw[i1 + 1:], ww[j1 + 1:], from_end=False)
    end, j_last = (len(bw) - 1, j1 + k) if k else (i1, j1)
    trimmed |= end < len(bw) - 1
    suffix = whisper[wt[j_last][2]:].strip().lstrip(",.;:!? ") if j_last < len(ww) - 1 else ""
    heard |= bool(suffix)
    # the book stretch with the punctuation that follows its last word
    stop = bt[end + 1][1] if end + 1 < len(bt) else len(book)
    core = book[bt[start][1]: stop].strip()
    if suffix:
        core = core.rstrip(",;: ")
    text = " ".join(p for p in (prefix, core, suffix) if p)
    return text, "book+heard" if heard else ("book-trimmed" if trimmed else "book")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--curation", default=str(DATA / "curation"))
    ap.add_argument("--version", default="sidon", help="the clips that are trained on: wav-VERSION, asr_VERSION.parquet")
    ap.add_argument("--speakers", nargs="+", type=int)
    ap.add_argument("--max-per", type=float, default=0.08, help="final text against whisper")
    ap.add_argument("--max-literal", type=float, default=0.20, help="final text against the literal recogniser")
    ap.add_argument("--max-cross", type=float, default=0.08, help="whisper against the literal recogniser, for a text taken from whisper alone")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    cur = pathlib.Path(a.curation)
    sfx = f"_{a.version}" if a.version else ""
    wav = cur / (f"wav-{a.version}" if a.version else "wav")
    cand = pd.read_parquet(cur / "candidates.parquet")[["id", "speaker_id", "text", "transcript_wav2vec"]]
    if a.speakers:
        cand = cand[cand.speaker_id.isin(a.speakers)]
    asr = pd.read_parquet(cur / f"asr{sfx}.parquet")[["id", "transcript"]].rename(columns={"transcript": "whisper"})
    df = cand.merge(asr, on="id")

    # literal transcripts, kept so that a rerun only computes the new clips
    lit_path = cur / f"literal{sfx}.parquet"
    lit = pd.read_parquet(lit_path) if lit_path.exists() else pd.DataFrame(columns=["id", "literal"])
    todo = df[~df.id.isin(set(lit.id))]
    if len(todo):
        model = Ctc(LITERAL_MODEL, "cuda" if torch.cuda.is_available() else "cpu")
        rows = []
        for k, r in enumerate(todo.itertuples(), 1):
            y, _ = librosa.load(wav / str(r.speaker_id) / f"{r.id}.wav", sr=SR)
            rows.append(dict(id=r.id, literal=letters(model(y)[0])))
            if k % 500 == 0 or k == len(todo):
                print(f"literal transcripts {k}/{len(todo)}", flush=True)
        lit = pd.concat([lit, pd.DataFrame(rows)], ignore_index=True)
        lit.to_parquet(lit_path, index=False)
    df = df.merge(lit, on="id")

    out = []
    for k, r in enumerate(df.itertuples(), 1):
        book = modernise(apply_asr_evidence(r.text, r.transcript_wav2vec)[0])
        w = (r.whisper or "").strip()
        row = dict(id=r.id, speaker_id=r.speaker_id, source="dropped", train_text=None,
                   per_book=round(per(book, w), 4), per_cross=round(per(w, r.literal), 4), per_final=None, per_literal=None)
        out.append(row)
        if re.search(r"\d", book + w) or DIALECT.search(book) or len(w.split()) < 3:
            continue
        text, source = merge(book, w)
        if text is None and row["per_cross"] <= a.max_cross:
            text, source = w, "whisper"
        if text is None:
            continue
        # whisper modernises some words whatever was said ("meneer" for "mijnheer"); where the
        # literal recogniser wrote the other form of such a pair, the text takes that form
        text = apply_asr_evidence(text, r.literal)[0]
        row["per_final"], row["per_literal"] = round(per(text, w), 4), round(per(text, r.literal), 4)
        if row["per_final"] <= a.max_per and row["per_literal"] <= a.max_literal and edges_agree(text, r.literal):
            row.update(source=source, train_text=text)
        if k % 1000 == 0:
            print(f"texts {k}/{len(df)}", flush=True)
    res = pd.DataFrame(out)
    res.to_parquet(cur / f"text_repair{sfx}.parquet", index=False)

    dur = None
    for name in (f"metrics{sfx}.parquet", "metrics.parquet"):
        if (cur / name).exists():
            dur = pd.read_parquet(cur / name)[["id", "out_dur"]]
            break
    res = res.merge(dur, on="id", how="left") if dur is not None else res.assign(out_dur=float("nan"))
    print(f"{len(res)} clips -> {cur / f'text_repair{sfx}.parquet'}")
    for (spk, src), g in res.groupby(["speaker_id", "source"]):
        print(f"  reader {spk}  {src:13s} {len(g):5d} clips  {g.out_dur.sum() / 3600:5.2f} h")


if __name__ == "__main__":
    main()
