#!/usr/bin/env python
"""A copy of a training set whose clips have silence added at both ends.

    python scripts/pad_clips.py s1724-3h --seconds 0.3 --workers 8

Half the CML-TTS clips begin within 20 ms of the first speech sound. Piper's training
cache keeps 0.25 s before and after the speech it detects in a clip, but it cannot keep
what is not there, so a voice trained on these clips learns to begin a sentence without
any lead-in about one time in four, and a recogniser then loses the first word (see
scripts/analyze_wer.py). With 0.3 s of silence added, every clip reaches the cache with
the same 0.25 s before and after the speech, as in the public voices.

Writes data/curation/wav-pad/<speaker>/<id>.wav for every clip of the set, and the set
itself as data/piper/SET-pad (same lines, same texts). A 5 ms fade at each end of the
original clip avoids a click where a clip was cut inside a sound. Train with

    AUDIO_DIR=data/curation/wav-pad jobs/train.sh RUN SET-pad

--src and --dst name other folders under data/curation, for example the restored clips:
    python scripts/pad_clips.py r1724-8h-edge --src wav-sidon --dst wav-sidon-pad
"""
import argparse
import shutil
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf

from common import DATA

SRC = DATA / "curation" / "wav"
DST = DATA / "curation" / "wav-pad"
FADE = 0.005


def pad(job):
    rel, seconds, src, dst = job
    out = dst / rel
    if out.exists():
        return 0
    y, sr = sf.read(str(src / rel), dtype="float32")
    n = min(int(FADE * sr), len(y) // 2)
    if n:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        y[:n] *= ramp
        y[-n:] *= ramp[::-1]
    silence = np.zeros(int(seconds * sr), dtype=np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), np.concatenate([silence, y, silence]), sr, subtype="PCM_16")
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("name", help="a set under data/piper, e.g. s1724-3h")
    ap.add_argument("--seconds", type=float, default=0.3, help="silence added at each end")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--src", default=SRC.name, help="folder of the clips under data/curation")
    ap.add_argument("--dst", default=DST.name, help="folder for the padded copies under data/curation")
    a = ap.parse_args()
    src, dst = DATA / "curation" / a.src, DATA / "curation" / a.dst

    src_set = DATA / "piper" / a.name
    lines = [l for l in (src_set / "metadata.csv").read_text(encoding="utf-8").splitlines() if l.strip()]
    jobs = [(l.split("|", 1)[0], a.seconds, src, dst) for l in lines]
    with Pool(a.workers) as pool:
        written = sum(pool.imap_unordered(pad, jobs, chunksize=64))

    dst_set = DATA / "piper" / f"{a.name}-pad"
    dst_set.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_set / "metadata.csv", dst_set / "metadata.csv")
    (dst_set / "padding.txt").write_text(
        f"{a.seconds} s of silence at each end and a {int(FADE * 1000)} ms fade, from {a.name}; audio in {dst}\n")
    (dst_set / ".unpacked").touch()   # jobs/delftblue_train.sh: nothing to unpack for this set
    print(f"{len(jobs)} clips of {a.name}: {written} written to {dst}, {len(jobs) - written} already there; set {dst_set.name}")


if __name__ == "__main__":
    main()
