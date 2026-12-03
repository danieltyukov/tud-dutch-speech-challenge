"""Move a training set between servers as one file.

A set is thousands of short WAV files, which copy slowly and which the DelftBlue file
system handles badly. `pack` writes one tar: every clip listed in
data/piper/NAME/metadata.csv encoded as FLAC (lossless, about half the size), plus the set
folder itself (metadata.csv, selection.parquet, stats.json). `unpack` restores the PCM 16
WAV files under data/curation/wav and the set folder under data/piper, sample for sample.

    python scripts/pack_trainset.py pack s2450-30h --out /path/on/server-a/s2450-30h.tar
    python scripts/pack_trainset.py unpack /path/on/server-b/s2450-30h.tar

--audio names another folder of clips under data/curation on both sides, for example the
restored clips: `pack r2450-8h-edge --audio wav-sidon --out ...`, `unpack ... --audio wav-sidon`.
"""
import argparse
import io
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor

import soundfile as sf

from common import DATA

WAV = DATA / "curation" / "wav"


def clips(name):
    with open(DATA / "piper" / name / "metadata.csv", encoding="utf-8") as f:
        return [line.split("|", 1)[0] for line in f if line.strip()]


def encode(job):
    rel, wav = job
    data, sr = sf.read(wav / rel, dtype="int16")
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="FLAC", subtype="PCM_16")
    return rel, buf.getvalue()


def decode(item):
    rel, blob, wav = item
    data, sr = sf.read(io.BytesIO(blob), dtype="int16")
    out = wav / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, data, sr, subtype="PCM_16")
    return rel


def pack(a):
    rels = clips(a.name)
    wav = DATA / "curation" / a.audio
    t0 = time.time()
    size = 0
    with tarfile.open(a.out, "w") as tar, ProcessPoolExecutor(a.workers) as pool:
        for f in sorted((DATA / "piper" / a.name).iterdir()):
            tar.add(f, arcname=f"piper/{a.name}/{f.name}")
        for rel, blob in pool.map(encode, [(r, wav) for r in rels], chunksize=64):
            info = tarfile.TarInfo(f"wav/{rel[:-4]}.flac")
            info.size = len(blob)
            info.mtime = int(t0)
            tar.addfile(info, io.BytesIO(blob))
            size += len(blob)
    print(f"packed {len(rels)} clips of {a.name}, {size / 1e9:.2f} GB of FLAC, in {time.time() - t0:.0f} s -> {a.out}")


def unpack(a):
    t0 = time.time()
    wav = DATA / "curation" / a.audio
    done, names, batch = 0, [], []
    with tarfile.open(a.tar) as tar, ProcessPoolExecutor(a.workers) as pool:
        def flush():
            nonlocal done
            done += sum(1 for _ in pool.map(decode, batch, chunksize=16))
            batch.clear()

        for m in tar:
            if m.name.startswith("wav/") and m.name.endswith(".flac"):
                batch.append((m.name[4:-5] + ".wav", tar.extractfile(m).read(), wav))
                if len(batch) >= 512:  # bounded, so the archive is never held in memory at once
                    flush()
            elif m.isfile() and m.name.startswith("piper/"):
                tar.extract(m, path=DATA, filter="data")
                names.append(m.name.split("/")[1])
        flush()
    for name in sorted(set(names)):
        want = clips(name)
        missing = [r for r in want if not (wav / r).exists()]
        print(f"{name}: {len(want)} clips listed, {len(missing)} missing")
        if missing:
            raise SystemExit(f"incomplete archive, first missing clip: {missing[0]}")
    print(f"unpacked {done} clips in {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("name", help="set folder under data/piper")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--audio", default=WAV.name, help="folder of the clips under data/curation")
    p.set_defaults(fn=pack)
    u = sub.add_parser("unpack")
    u.add_argument("tar")
    u.add_argument("--workers", type=int, default=8)
    u.add_argument("--audio", default=WAV.name, help="folder to write the clips to under data/curation")
    u.set_defaults(fn=unpack)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
