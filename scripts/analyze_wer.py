#!/usr/bin/env python
"""Where in the sentence a voice is misrecognised, and how its audio begins.

    python scripts/analyze_wer.py reports/wer200

Reads the transcripts.json that eval_wer.py writes per voice and prints, for each voice:
WER, how often the first word of the sentence is wrong or missing, the error rate of the
first three words against the rest, and the share of transcripts without any punctuation
(Whisper falls back to that style when audio begins abruptly). Where the wavs are still
in the folder it adds the silence before the speech starts.

Written on 16 Nov 2026, when the fine-tuned voices lost the first word in 14 to 22 percent
of the sentences against 3 percent for the public voice: half the CML-TTS clips begin
without any silence, and the voice learned to begin that way.
"""
import difflib
import glob
import json
import re
import string
import sys
import wave
from pathlib import Path

import numpy as np

PUNCT = str.maketrans("", "", string.punctuation + "„”“’‘…«»")


def words(text):
    return re.sub(r"\s+", " ", text.lower().translate(PUNCT)).strip().split()


def wrong_positions(ref, hyp):
    bad = set()
    for tag, i1, i2, _, _ in difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False).get_opcodes():
        if tag != "equal":
            bad.update(range(i1, max(i2, i1 + 1)))
    return {b for b in bad if b < len(ref)}


def lead_silence(path, frame=0.005):
    """Seconds before the level first comes within 35 dB of the file's peak frame."""
    with wave.open(str(path)) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    n = int(sr * frame)
    k = len(x) // n
    if k == 0:
        return 0.0
    db = 10 * np.log10((x[: k * n].reshape(k, n) ** 2).mean(axis=1) + 1e-12)
    active = np.where(db > max(-40.0, db.max() - 35.0))[0]
    return float(active[0] * frame) if len(active) else 0.0


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1])
    print(f"{'voice':54s} {'WER':>6s} {'first word':>11s} {'first 3':>8s} {'rest':>6s} {'no punct.':>10s} {'lead ms':>8s} {'under 10 ms':>12s}")
    for path in sorted(glob.glob(str(root / "*" / "transcripts.json"))):
        voice = Path(path).parent.name
        rows = json.load(open(path))
        first = plain = e3 = w3 = er = wr = 0
        for t in rows:
            ref, hyp = words(t["ref"]), words(t["hyp"])
            bad = wrong_positions(ref, hyp)
            first += 0 in bad
            plain += not any(c in t["hyp"] for c in ".,?!")
            e3 += len([b for b in bad if b < 3]); w3 += min(3, len(ref))
            er += len([b for b in bad if b >= 3]); wr += max(len(ref) - 3, 0)
        wavs = sorted(glob.glob(str(Path(path).parent / "*.wav")))
        lead = np.array([lead_silence(w) for w in wavs])
        onset = f"{np.median(lead) * 1000:8.0f} {(lead < 0.010).mean():12.0%}" if len(lead) else f"{'':8s} {'':12s}"
        n = len(rows)
        print(f"{voice:54s} {(e3 + er) / (w3 + wr):6.3f} {first / n:11.0%} {e3 / w3:8.3f} {er / wr:6.3f} {plain / n:10.0%} {onset}")


if __name__ == "__main__":
    main()
